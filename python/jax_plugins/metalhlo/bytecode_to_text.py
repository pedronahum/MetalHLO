#!/usr/bin/env python3
"""Convert MLIR bytecode (stdin) to MLIR text (stdout).

Canonical converter used by the MetalHLO PJRT plugin to deserialize
MLIR bytecode sent by JAX. This is the single source of truth for
bytecode-to-text conversion; the Swift code reads this file at runtime.
"""
import sys, re
from jax._src.interpreters.mlir import make_ir_context
from jaxlib.mlir._mlir_libs import _stablehlo
ctx = make_ir_context()
bytecode = sys.stdin.buffer.read()
module = _stablehlo.deserialize_portable_artifact(ctx, bytecode)
text = str(module)
# Note: shadow fixing moved after sdy stripping (see _fix_shadows below)
# Strip module attributes (our parser doesn't handle them)
text = re.sub(r'(module @\S+)\s+attributes\s+\{[^}]*\}', r'\1', text)
# Strip 'public' visibility on func.func
text = text.replace('func.func public ', 'func.func ')
# Strip result annotations like {jax.result_info = "..."}
text = re.sub(r'\{jax\.\w+\s*=\s*"[^"]*"\}', '', text)
# Strip SDY sharding mesh declarations and annotations
# JAX 0.12+ attaches trailing attributes like `{stablehlo.mesh = {axes = []}}`
# to `sdy.mesh` declarations; strip the full line.
text = re.sub(r'^\s*sdy\.mesh\s+@\S+\s*=\s*<[^>]*>.*$', '', text, flags=re.MULTILINE)
text = re.sub(r'\{sdy\.sharding\s*=\s*#sdy\.sharding<[^>]*>\}', '', text)
# Strip sdy.sharding_constraint passthrough ops:
#   %out = sdy.sharding_constraint %in <@mesh, [...]> : type
# Replace uses of %out with %in ONLY within the same function body.
# Global replacement would rename %out in other functions too, which
# can create SSA name collisions (e.g., %0 in @threefry2x32).
def _strip_sdy_constraints(text):
    constraints = list(re.finditer(
        r'^\s*(%\S+)\s*=\s*sdy\.sharding_constraint\s+(%\S+)\s.*$',
        text, re.MULTILINE))
    if not constraints:
        return text
    lines = text.split('\n')
    # Find function boundaries
    func_bounds = []  # (start_line, end_line)
    cur_start = None
    for i, line in enumerate(lines):
        if re.match(r'\s*func\.func\b', line):
            cur_start = i
        elif re.match(r'\s*\}\s*$', line) and cur_start is not None:
            func_bounds.append((cur_start, i))
            cur_start = None
    # Process each constraint
    for m in constraints:
        out_name, in_name = m.group(1), m.group(2)
        line_num = text[:m.start()].count('\n')
        # Find which function this constraint belongs to
        func_start, func_end = 0, len(lines) - 1
        for start, end in func_bounds:
            if start <= line_num <= end:
                func_start, func_end = start, end
                break
        # Remove the constraint line
        for i in range(func_start, func_end + 1):
            if 'sdy.sharding_constraint' in lines[i] and out_name in lines[i]:
                lines[i] = ''
                break
        # Replace %out with %in only within this function
        pat = re.compile(re.escape(out_name) + r'(?=[^a-zA-Z0-9_#]|$)')
        for i in range(func_start, func_end + 1):
            lines[i] = pat.sub(in_name, lines[i])
    return '\n'.join(lines)
text = _strip_sdy_constraints(text)
# Preserve precision_config and precision attributes — they carry
# semantically meaningful information about requested numerical behavior.
# The parser handles these and maps them to the appropriate precision policy.
# Fix SSA shadows AFTER sdy stripping — the sdy.sharding_constraint
# replacement can rename %0 to %arg0 globally, creating collisions
# in other functions. Rename LHS of shadow defs + next-line uses.
def _fix_shadows(t):
    ls = t.split('\n')
    o = []
    ps = set()
    sn = 0
    rn = None
    for l in ls:
        fm = re.match(r'\s*func\.func\s+(?:private\s+)?@\w+\(([^)]*)\)', l)
        if fm:
            ps = set(re.findall(r'(%arg\d+)', fm.group(1)))
            rn = None
        if re.match(r'\s*\}\s*$', l):
            ps = set()
            rn = None
        if rn:
            old2, new2 = rn
            l = re.sub(re.escape(old2) + r'(?=[^a-zA-Z0-9_#]|$)', new2, l)
            rn = None
        dm = re.match(r'^(\s*)(%arg\d+)(\s*=\s*)', l)
        if dm and dm.group(2) in ps:
            old2 = dm.group(2)
            new2 = f'%_shd{sn}'
            sn += 1
            l = l[:dm.start(2)] + new2 + l[dm.end(2):]
            rn = (old2, new2)
        o.append(l)
    return '\n'.join(o)
text = _fix_shadows(text)
# Rewrite the chlo.top_k composite to our dedicated stablehlo.top_k op
# BEFORE the generic composite->func.call rewrite below. JAX lowers
# jax.lax.top_k to:
#   %r:2 = stablehlo.composite "chlo.top_k" %x
#       {composite_attributes = {k = K : i64}, decomposition = @impl, ...}
#       : (intype) -> (vtype, itype)
# whose decomposition is an iota + 2-operand stablehlo.sort + slice. The
# generic composite rewrite can't absorb that body on the fast path (no
# comparator-region sort), and its regex also chokes on the nested
# {composite_attributes = {...}} braces. Instead, collapse the composite
# to a single top_k op the parser lowers directly, and drop the now
# orphaned decomposition function.
topk_impls = []
def rewrite_topk(m):
    results, operand, k, sig = m.group(1), m.group(2), m.group(3), m.group(4)
    dm = re.search(r'decomposition\s*=\s*@([\w.]+)', m.group(0))
    if dm:
        topk_impls.append(dm.group(1))
    return f'{results} = stablehlo.top_k {operand} {{k = {k}}} : {sig}'
# %r:2 = stablehlo.composite "chlo.top_k" %x
#     {composite_attributes = {k = K : i64}, decomposition = @impl, ...} : sig
text = re.sub(
    r'(%\S+:2)\s*=\s*stablehlo\.composite\s+"chlo\.top_k"\s+(%\S+)\s*'
    r'\{[^{}]*\{[^{}]*k\s*=\s*(\d+)[^{}]*\}[^{}]*\}\s*:\s*'
    r'(\([^)]*\)\s*->\s*\([^)]*\))',
    rewrite_topk, text)
# Remove orphaned chlo.top_k.impl decomposition functions (balanced-brace
# body) — nothing calls them once the composite is gone.
for fn in set(topk_impls):
    text = re.sub(
        r'\n\s*func\.func\s+private\s+@' + re.escape(fn) +
        r'\b.*?\n\s*\}\s*(?=\n)',
        '\n', text, flags=re.DOTALL)
# Rewrite stablehlo.composite to a func.call to its decomposition
# function. The composite op groups other ops behind a name (e.g.
# "chlo.erf"), and StableHLO emits the actual implementation as a
# private func.func @<decomposition>. Our parser doesn't model
# composite directly, but the existing func.call inliner downstream
# can already absorb the decomposition body once we turn the
# composite into a call.
# Pattern:
#   %r = stablehlo.composite "name" %a, %b {decomposition = @fn, ...} : (...) -> ...
# Becomes:
#   %r = func.call @fn(%a, %b) : (...) -> ...
text = re.sub(
    r'stablehlo\.composite\s+"[^"]*"\s+([^{]+?)\s*\{[^}]*decomposition\s*=\s*@([\w.]+)[^}]*\}',
    r'func.call @\2(\1)',
    text
)
# Convert generic form inherent attributes <{...}> to {...}
text = text.replace('<{', '{')
text = text.replace('}>', '}')
# Convert #stablehlo.gather<...> and #stablehlo.scatter<...> attributes
# to inline brace form: #stablehlo.gather<body> → {body}
text = re.sub(r'#stablehlo\.(?:gather|scatter)<([^>]*)>', r'{\1}', text)
# Convert generic form operations: "stablehlo.op"(%a, %b) <{attrs}> to stablehlo.op %a, %b, attrs
text = re.sub(r'"stablehlo\.(\w+)"\(([^)]*)\)\s*<', r'stablehlo.\1 \2, ', text)
# Handle "stablehlo.op"(%a, %b) {attrs} ({region}) : type
# The {attrs} block contains key=value pairs. For scatter/gather with regions,
# we need to unwrap the outer {} and leave attrs inline.
def convert_generic_op_with_attrs(m):
    op = m.group(1)
    operands = m.group(2)
    attrs = m.group(3)
    return f'stablehlo.{op} {operands}, {attrs}'
# Match: "stablehlo.op"(operands) {attrs-no-nested-braces}
# Use [^{}]* for attrs without nested braces, handle nested {} for dim_numbers
text = re.sub(
    r'"stablehlo\.(\w+)"\(([^)]*)\)\s*\{((?:[^{}]|\{[^{}]*\})*)\}',
    convert_generic_op_with_attrs,
    text
)
# Strip 'array<i64: ...>' wrapping on slice_sizes (convert to plain list)
text = re.sub(r'array<i\d+:\s*([^>]*)>', r'[\1]', text)
# Convert dynamic_slice 'sizes' to 'slice_sizes'
text = re.sub(r',\s*sizes\s*=\s*\[', ', slice_sizes = [', text)
# Convert convolution parenthesized operands to standard form
text = re.sub(r'stablehlo\.convolution\(([^)]+)\)\s*dim_numbers',
               r'stablehlo.convolution \1, dim_numbers', text)
text = re.sub(r'\bdim_numbers\s*=', 'dimension_numbers =', text)
# Expand convolution window= {...} to individual attributes
def expand_conv_window(m):
    wb = m.group(1)
    r = ''
    s = re.search(r'stride\s*=\s*(\[[^\]]*\])', wb)
    if s: r += ', window_strides = ' + s.group(1)
    # Match padding in any of: [[a,b]], [[a,b],[c,d],...], or [a,b]
    p = re.search(r'pad\s*=\s*(\[\s*(?:\[[^\]]*\]\s*,?\s*)+\]|\[[^\]]*\])', wb)
    if p: r += ', padding = ' + p.group(1)
    l = re.search(r'lhs_dilate\s*=\s*(\[[^\]]*\])', wb)
    if l: r += ', lhs_dilation = ' + l.group(1)
    d = re.search(r'rhs_dilate\s*=\s*(\[[^\]]*\])', wb)
    if d: r += ', rhs_dilation = ' + d.group(1)
    return r
text = re.sub(r',\s*window\s*=\s*\{([^}]*)\}', expand_conv_window, text)
# Inline trailing conv attribute block (use [^}\n]* to avoid crossing lines)
def inline_conv_attrs(m):
    a = re.sub(r'\s*:\s*i\d+', '', m.group(1))
    return ', ' + a.strip() + ' :'
text = re.sub(r' \{([^}\n]*(?:batch_group_count|feature_group_count)[^}\n]*)\} :',
               inline_conv_attrs, text)
# Clean up extra whitespace from removals
text = re.sub(r'\n\s*\n\s*\n', '\n\n', text)
sys.stdout.write(text)
