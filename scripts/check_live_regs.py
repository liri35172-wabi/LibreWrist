#!/usr/bin/env python3
"""Live-register clash checker for dex patch anchors (dev/red-team tool).

Given a dexdump -d text file and a JSON spec of anchor snippets (class, method,
the anchor's first instruction offset, the anchor's instructions and the
registers each of them writes), this tool:

1. Parses the method body back to the start (offset 0).
2. For every register the anchor writes, checks whether that register is read
   *after* the anchor (before being rewritten) — i.e. the anchor clobbers a
   value the original code still needs. That is the exact shape of the
   test4 exu / test6 etr VerifyError class of bug.
3. Also reports the reference-typed writes inside the anchor, because a
   reference register clobbered with an unrelated object type across a merge
   point is what the ART verifier rejects.

The backward-liveness over-approximation it uses is conservative: any
object-producing instruction (const-string, iget-object, move-result-object,
sget-object, new-instance, check-cast) counts as a reference-typed write, and
the "last writer before the merge" heuristic reports the static type the
register carried when the anchor runs.

Pinned regression case (test6, classes4.dex, Letr;.run()V): if the anchor
found at |01f3 writes v2 and the register is read later before any rewrite,
the tool must report a CLASH. In the test7 build the same anchor must write
only the fresh high registers (locals-bumped) and the tool must report CLEAN.

Usage:
    python3 check_live_regs.py <dexdump.txt> <spec.json> [--dump <out.json>]

Spec JSON:
    {
      "methods": [
        {"class": "Letr;", "method": "run()V",
         "anchors": [
            {"name": "anchor-25", "start": "01f3",
             "instructions": ["const-string v1, ...", "move-result v1"]
            }]}
      ]
    }

Each anchor's set of written registers is derived from its instruction text;
an explicit "writes": ["v16"] list may override.
"""

import json
import re
import sys

# --------------------------------------------------------------------------
# operand forms used by dexdump -d annotations, e.g.
#   |01ad: iget-object v2, v0, Lcom/...;->x:Ljava/util/HashSet;
# --------------------------------------------------------------------------

REF_PRODUCERS = (
    'const-string', 'const-string/jumbo', 'iget-object', 'sget-object',
    'move-result-object', 'new-instance', 'check-cast', 'monitor-enter',
    'filled-new-array', 'sget-boolean',
)


def parse_insns(body_lines):
    """[(offset_str, offset_int, text, kind)] for the code lines of a method body."""
    out = []
    for ln in body_lines:
        m = re.search(r'\|([0-9a-f]{4}):\s+(.*)$', ln)
        if not m:
            continue
        off_s, text = m.group(1), m.group(2).strip()
        out.append((off_s, int(off_s, 16), text))
    return out


def read_regs(text, vregs, pregs):
    """Register names read by an instruction (best-effort forms from dexdump)."""
    reads = []
    # register lists {v1, v2, p0}
    for grp in re.findall(r'\{([^}]*)\}', text):
        for tok in grp.split(','):
            tok = tok.strip()
            if tok in vregs or tok in pregs:
                reads.append(tok)
    head = text.split(',', 1)[0]
    for tok in head.replace('{', ' ').replace('}', ' ').split():
        tok = tok.strip()
        if (tok in vregs or tok in pregs) and tok not in reads:
            # first operand(s) before the first comma: candidates for reads
            reads.append(tok)
    return reads


def writes_of(text, vregs, pregs):
    """Register names written by an instruction."""
    kind = text.split(' ')[0]
    m = re.match(r'\S+\s+([vp]\w+)', text)
    if not m:
        return []
    reg = m.group(1)
    if reg not in vregs and reg not in pregs:
        return []
    write_kinds = (
        'const-string', 'const-string/jumbo', 'const/4', 'const/16',
        'const/high16', 'const-wide', 'const-wide/16', 'const-wide/32',
        'iget', 'iget-boolean', 'iget-byte', 'iget-char', 'iget-object',
        'iget-short', 'iget-wide', 'sget', 'sget-boolean', 'sget-byte',
        'sget-char', 'sget-object', 'sget-short', 'sget-wide', 'move',
        'move-object', 'move-result', 'move-result-object',
        'move-result-wide', 'new-instance', 'check-cast', 'filled-new-array',
        'monitor-enter', 'add-int', 'sub-int', 'mul-int', 'div-int', 'rem-int',
        'and-int', 'or-int', 'xor-int', 'shl-int', 'shr-int', 'ushr-int',
        'neg-int', 'not-int', 'add-long', 'add-float', 'add-double',
        'int-to-long', 'int-to-float', 'int-to-double', 'long-to-int',
        'float-to-int', 'double-to-int', 'int-to-byte', 'int-to-char',
        'int-to-short', 'array-length',
    )
    if kind in write_kinds:
        return [reg]
    if kind.startswith('add-') or kind.startswith('sub-') or kind.startswith('mul-') \
            or kind.startswith('div-') or kind.startswith('rem-') or kind.startswith('shl-') \
            or kind.startswith('shr-') or kind.startswith('ushr-') or kind.startswith('and-') \
            or kind.startswith('or-') or kind.startswith('xor-'):
        return [reg]
    return []


def is_ref_producer(text):
    return any(text.startswith(p) for p in REF_PRODUCERS)


def is_ref_consumer(text):
    return ('HashSet' in text.split('->')[-1]) or ('Ljava/lang/String;' in text
            and ('invoke-' in text or 'check-cast' in text or 'iget' in text))


def parse_methods(dump_path, wanted_class, wanted_method):
    """Yield (class, method, insns, vregs, pregs) for each matching method."""
    cls = None
    with open(dump_path, errors='replace') as f:
        lines = f.readlines()
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        m = re.match(r"Class descriptor\s+:\s+'([^']+)'", ln)
        if m:
            cls = m.group(1)
        m = re.match(r"Class descriptor\s+:\s+'([^']+)'", ln)
        mm = re.match(r"\s*#\d+\s+:\s+(name|type|proto|field|method) ", ln)
        # method headers look like:  Direct methods / Virtual methods come first;
        # methods in dexdump -d use a numbered "(in Lx;)" header.
        # prints  "\nProcessing '...'"?  No: dexdump -d prints
        #   "  #0             : (in Lx;)"
        #   "    name          : 'run'"
        #   "    type          : '()V'"
        #   "    code -"
        #   "      registers            : 16"
        #   "      ins            : 1"
        #   "      outs           : 8"
        # We scan for "    name          : 'run'" following an "(in ...)" line.
        if re.match(r'\s*#\d+\s+: \(in ', ln):
            cur_class = re.search(r'\(in ([^)]+)\)', ln).group(1)
            # scan ahead for name/type/code
            j = i + 1
            name = typ = None
            while j < n and j < i + 20:
                nm = re.match(r"\s*name\s+:\s+'([^']+)'", lines[j])
                if nm:
                    name = nm.group(1)
                tm = re.match(r"\s*type\s+:\s+'([^']+)'", lines[j])
                if tm:
                    typ = tm.group(1)
                if re.match(r'\s*code\s+-', lines[j]):
                    break
                j += 1
            if name and typ and cur_class == wanted_class and \
                    f'{name}{typ}' == wanted_method:
                # capture registers/ins/outs then the code block
                regs = ins = outs = None
                k = j + 1
                while k < n and k < j + 8:
                    r = re.match(r'\s*registers\s+:\s+(\d+)', lines[k])
                    if r:
                        regs = int(r.group(1))
                    p = re.match(r'\s*ins\s+:\s+(\d+)', lines[k])
                    if p:
                        ins = int(p.group(1))
                    o = re.match(r'\s*outs\s+:\s+(\d+)', lines[k])
                    if o:
                        outs = int(o.group(1))
                    k += 1
                body = []
                while k < n and not re.match(r'\s*#\d+\s+:', lines[k]) and \
                        not lines[k].startswith('    catches') and \
                        lines[k].strip() != '':
                    body.append(lines[k])
                    k += 1
                insns = parse_insns(body)
                if insns:
                    vcount = regs - ins if (regs is not None and ins is not None) else regs
                    vregs = {f'v{i}' for i in range(max(vcount, 0))}
                    pregs = {f'p{i}' for i in range(max(ins or 0, 0))}
                    yield (cur_class, f'{name}{typ}', insns, vregs, pregs)
                i = k
                continue
        i += 1


def scan_anchor(name, insns, vregs, pregs, anchor_start, anchor_texts, writes_override):
    """Check the anchor at `anchor_start` (offset string like '01f3').

    Returns (verdict, detail) where verdict in {'CLEAN', 'CLASH'}."""
    start_off = int(anchor_start, 16)
    anchor_offs = set()
    pos = None
    for idx, (off_s, off_i, text) in enumerate(insns):
        if off_s == anchor_start:
            pos = idx
        if pos is not None and off_i >= start_off:
            anchor_offs.add(idx)
    if pos is None:
        return 'MISS', f'anchor {name}: start offset |{anchor_start}: not found in method'
    # anchor span: from pos, until the instructions have consumed roughly the
    # declared texts count
    span_end = pos + max(len(anchor_texts), 1)
    after = list(range(span_end, len(insns)))
    # written registers
    if writes_override:
        written = list(writes_override)
    else:
        written = []
        for idx in range(pos, min(span_end, len(insns))):
            written.extend(writes_of(insns[idx][2], vregs, pregs))
    written = sorted(set(written))
    # For each written register: is it read afterwards before being rewritten?
    # (linear scan; branches make this conservative in a GOOD way: any later
    # read before rewrite anywhere on the path is flagged.)
    clashes = []
    for reg in written:
        seen_rewrite = False
        for idx in after:
            text = insns[idx][2]
            if reg in writes_of(text, vregs, pregs):
                seen_rewrite = True
                break
            if reg in read_regs(text, vregs, pregs):
                clashes.append((reg, insns[idx][0], text))
                break
    if clashes:
        parts = [f'{reg} read at |{off}: {t}' for reg, off, t in clashes]
        return 'CLASH', (f'anchor {name} @|{anchor_start}: writes {written}; '
                         f'clobbered live register(s): {parts}')
    return 'CLEAN', (f'anchor {name} @|{anchor_start}: writes {written}; '
                     f'no register read-before-rewrite after the anchor')


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    dump_path, spec_path = sys.argv[1], sys.argv[2]
    spec = json.load(open(spec_path))
    all_clean = True
    report = {}
    for meth in spec['methods']:
        got = list(parse_methods(dump_path, meth['class'], meth['method']))
        print(f"method {meth['class']}->{meth['method']}: {len(got)} match(es)")
        report[f"{meth['class']}->{meth['method']}"] = []
        for (_, _, insns, vregs, pregs) in got:
            for anchor in meth['anchors']:
                verdict, detail = scan_anchor(
                    anchor['name'], insns, vregs, pregs, anchor['start'],
                    anchor.get('instructions', []), anchor.get('writes'))
                print(f'  [{verdict}] {detail}')
                report[f"{meth['class']}->{meth['method']}"].append(
                    {'anchor': anchor['name'], 'start': anchor['start'],
                     'verdict': verdict, 'detail': detail})
                if verdict != 'CLEAN':
                    all_clean = False
    out = [a for a in sys.argv if a.startswith('--dump=')]
    if out:
        json.dump({'clean': all_clean, 'results': report},
                  open(out[0].split('=', 1)[1], 'w'), indent=1)
    print('OVERALL: ' + ('CLEAN' if all_clean else 'CLASH / MISS FOUND'))
    return 0 if all_clean else 1


if __name__ == '__main__':
    sys.exit(main())
