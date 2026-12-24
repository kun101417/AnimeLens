import re

def normalize_attribute_connectors(query, attributes):
    if not query or not attributes:
        return query
    attrs = sorted(attributes, key=len, reverse=True)
    pat = re.compile(r'(不是|不要|非|不含|没有|不)?(' + '|'.join(re.escape(a) for a in attrs) + r')')
    parts, pos, neg_chain = [], 0, False
    conn = re.compile(r'^\s*(?:和|且|也|以及|、)\s*$')
    for m in pat.finditer(query):
        gap = query[pos:m.start()]
        if parts:
            if conn.match(gap):
                if neg_chain and not m.group(1):
                    parts.append(' 不' + m.group(2))
                    neg_chain = True
                else:
                    parts.append(' ' + m.group(0))
                    neg_chain = bool(m.group(1))
            else:
                parts.append(gap)
                parts.append(m.group(0))
                neg_chain = bool(m.group(1))
        else:
            parts.append(gap)
            parts.append(m.group(0))
            neg_chain = bool(m.group(1))
        pos = m.end()
    parts.append(query[pos:])
    return ''.join(parts)
