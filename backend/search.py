"""Transparent bilingual tag search. CCIP is image-only; this is not a text embedding model."""
import re
from .sources import normalize
from .attribute_query import normalize_attribute_connectors

TAG_ZH = {
 'black_hair':'黑发','white_hair':'白发','silver_hair':'银发','blonde_hair':'金发','brown_hair':'棕发',
 'blue_hair':'蓝发','pink_hair':'粉发','red_hair':'红发','purple_hair':'紫发','green_hair':'绿发',
 'long_hair':'长发','short_hair':'短发','twintails':'双马尾','ponytail':'单马尾','braid':'辫子',
 'blue_eyes':'蓝瞳','red_eyes':'红瞳','green_eyes':'绿瞳','purple_eyes':'紫瞳','brown_eyes':'棕瞳',
 'glasses':'眼镜','school_uniform':'校服','serafuku':'水手服','maid':'女仆','cat_ears':'猫耳',
 'hairband':'发箍','ribbon':'丝带','sword':'剑','hat':'帽子','ahoge':'呆毛','heterochromia':'异色瞳',
 'eyepatch':'眼罩','military_uniform':'军装','kimono':'和服','elf':'精灵','pointy_ears':'尖耳',
 'black_pantyhose':'黑丝','black_thighhighs':'黑丝','black_legwear':'黑丝',
 'white_pantyhose':'白丝','white_thighhighs':'白丝','white_legwear':'白丝',
 'loli':'萝莉','petite':'萝莉','child':'萝莉',
 'mature_female':'御姐','office_lady':'御姐','tall_female':'御姐',
 'jk':'JK','pleated_skirt':'JK','blazer':'JK',
 '1girl':'少女','1boy':'少年','bishounen':'少年',
 'mature_male':'大叔','facial_hair':'大叔','beard':'大叔','mustache':'大叔','stubble':'大叔','goatee':'大叔','bara':'大叔',
 'old':'老年','old_man':'老年','old_woman':'老年','white_beard':'老年','grey_beard':'老年',
}
SYNONYMS = {'黑色头发':'黑发','银白色头发':'银发','白色头发':'白发','金色头发':'金发','棕色头发':'棕发',
 '粉色头发':'粉发','蓝色头发':'蓝发','红色眼睛':'红瞳','蓝色眼睛':'蓝瞳','绿色眼睛':'绿瞳',
 '紫色眼睛':'紫瞳','双马尾辫':'双马尾','水手制服':'水手服','学生制服':'校服','眼罩少女':'眼罩',
 '黑色丝袜':'黑丝','白色丝袜':'白丝','jk制服':'JK','jk':'JK',
 '老人':'老年','老头':'老年','老爷爷':'老年','老奶奶':'老年','中年大叔':'大叔'}

def translated_attributes(wiki_body):
    # Only use explicitly linked appearance tags from the wiki, not arbitrary substring mentions.
    linked = re.findall(r'\[\[([^\]|]+)',wiki_body)
    return sorted({TAG_ZH[t.replace(' ','_')] for t in linked if t.replace(' ','_') in TAG_ZH})

def search(rows, query, work='', attr=''):
    query=query.strip().lower()
    normalized_query=normalize(query)
    literal=bool(query and any(normalized_query==normalize(n) for row in rows
                 for n in [row['name'],row.get('name_cn',''),*row.get('aliases',[]),*row.get('work_titles',[])] if n))
    if not literal:
        for a,b in sorted(SYNONYMS.items(),key=lambda x:-len(x[0])):
            query=query.replace(a,b)
        colors={'黑':'黑发','白':'白发','银白':'银发','银':'银发','金':'金发','棕':'棕发','褐':'棕发',
                '蓝':'蓝发','粉红':'粉发','粉':'粉发','红':'红发','紫':'紫发','绿':'绿发'}
        pattern=r'(银白|粉红|黑|白|银|金|棕|褐|蓝|粉|红|紫|绿)(?:色)?(长|短)?(?:头发|发)'
        query=re.sub(pattern,lambda m:colors[m[1]]+(' '+m[2]+'发' if m[2] else ''),query)
        for a,b in TAG_ZH.items():
            query=query.replace(a,b).replace(a.replace('_',' '),b)
        attribute_pattern='|'.join(sorted(map(re.escape,TAG_ZH.values()),key=len,reverse=True))
        query=re.sub(r'(?:戴着?|佩戴|穿着?|身穿|留着?|有着|拥有)[ \t]*('+attribute_pattern+')',r'\1',query)
        if any(v in query for v in TAG_ZH.values()):
            for _ in range(3):query=re.sub(r'^(?:帮我找(?:一下)?|我想找|一个|一位)[ \t]*','',query)
            query=re.sub(r'(?:的)?(?:动漫)?(?:角色|人物)[。？?！!]*$','',query)
        query=normalize_attribute_connectors(query,list(TAG_ZH.values()))
    wanted=[] if literal else [v for v in TAG_ZH.values() if v in query]
    parsed_query=normalize(query)
    # Simple negation has an explicit meaning. Unparsed prose is handled as keyword search.
    negative=[v for v in wanted if re.search(r'(?:不是|不要|非|不含|没有|不)'+re.escape(v),query)]
    wanted=[v for v in wanted if v not in negative]
    remainder=query
    for v in negative:remainder=re.sub(r'(?:不是|不要|非|不含|没有|不)'+re.escape(v),' ',remainder)
    for v in wanted:remainder=remainder.replace(v,' ')
    remainder=re.sub(r'[，,、。；;]+',' ',remainder).strip()
    normalized_remainder=normalize(remainder)
    identity_match=bool(normalized_remainder and any(normalized_remainder==normalize(n)
        for r in rows for n in [r['name'],r.get('name_cn',''),*r.get('aliases',[])] if n))
    work_q=work.strip().lower()
    work_norm=normalize(work_q) if work_q else ''
    req_attrs=[a.strip() for a in re.split(r'[,，\s]+',attr) if a.strip()] if attr else []
    output=[]
    for row in rows:
        attrs=row.get('attributes',[])
        if work_q:
            titles=[t for t in row.get('work_titles',[]) if t]
            if not any(work_q in t.lower() or (work_norm and work_norm in normalize(t)) for t in titles):
                continue
        if req_attrs and not all(a in attrs for a in req_attrs):
            continue
        if any(v in attrs for v in negative):
            continue
        text=' '.join([row['name'],row.get('name_cn',''),*row.get('aliases',[]),*row.get('work_titles',[]),row.get('danbooru_tag') or '',*attrs]).lower()
        exact=bool(query and parsed_query in normalize(text))
        hits=[v for v in wanted if v in attrs]
        if wanted and len(hits)!=len(wanted):
            continue
        if (wanted or negative) and remainder:
            names_text=' '.join([row['name'],row.get('name_cn',''),*row.get('aliases',[])]).lower()
            remaining_text=names_text if identity_match else text
            if not all(t in remaining_text for t in remainder.split()):continue
        if query and not wanted and not negative and not exact and not all(t in text for t in query.split()):
            continue
        names=[row['name'],row.get('name_cn',''),*row.get('aliases',[])]
        name_exact=any(parsed_query==normalize(n) for n in names if query and n)
        name_part=any(parsed_query in normalize(n) for n in names if query and n)
        matched=list(dict.fromkeys([*hits,*req_attrs]))
        output.append(dict(row,search_score=len(hits)+int(exact)*10+int(name_part)*20+int(name_exact)*100,matched_attributes=matched))
    return sorted(output,key=lambda x:-x['search_score'])
