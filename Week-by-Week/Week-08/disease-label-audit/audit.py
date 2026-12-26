"""Audit selected exact diagnosis tokens in train and validation patients only."""
import csv, json, random, re
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
META=ROOT/'ECG-Dataset'/'AttributesDictionary.csv'
MAPPING=ROOT/'new work'/'Week7'/'experimental'/'multilabel_base16'/'target_mapping.json'

def tokens(value):
    return {x.strip().strip("'\"").strip() for x in value.split(';') if x.strip()}

def age_group(row):
    text=row['Age']; assert text.endswith('d') and text[:-1].isdigit()
    a=int(text[:-1]); return '<365d' if a<365 else '365-1824d' if a<1825 else '>=1825d'

def summary(rows, exact):
    pos=[r for r in rows if tokens(r['ICD-10 code']) & exact]
    out={'records':len(pos),'patients':len({r['Patient_ID'] for r in pos}),
         'ages':{},'leads':{},'exact_token_counts':{},
         'patients_also_q210':len({r['Patient_ID'] for r in pos if 'Q21.0' in tokens(r['ICD-10 code'])}),
         'records_also_q210':sum('Q21.0' in tokens(r['ICD-10 code']) for r in pos)}
    for group in ('<365d','365-1824d','>=1825d'):
        sub=[r for r in pos if age_group(r)==group]
        out['ages'][group]={'records':len(sub),'patients':len({r['Patient_ID'] for r in sub})}
    for lead in ('9','12'):
        sub=[r for r in pos if r['Lead']==lead]
        out['leads'][lead]={'records':len(sub),'patients':len({r['Patient_ID'] for r in sub})}
    for token in sorted(exact):
        sub=[r for r in pos if token in tokens(r['ICD-10 code'])]
        out['exact_token_counts'][token]={'records':len(sub),'patients':len({r['Patient_ID'] for r in sub})}
    return out

def main():
    mapping=json.loads(MAPPING.read_text(encoding='utf-8'))
    exact_to_base=mapping['exact_to_base']; base_codes=mapping['base_codes_in_model_order']
    with META.open(encoding='utf-8-sig',newline='') as f: all_rows=list(csv.DictReader(f))
    # Membership is reproduced from patient IDs; no held-out labels are counted.
    ids=sorted({r['Patient_ID'] for r in all_rows});random.Random(42).shuffle(ids)
    n=int(.7*len(ids));m=n+int(.15*len(ids));train_ids=set(ids[:n]);val_ids=set(ids[n:m]);hold=set(ids[m:])
    assert (len(train_ids),len(val_ids),len(hold))==(8150,1746,1747)
    train=[r for r in all_rows if r['Patient_ID'] in train_ids];val=[r for r in all_rows if r['Patient_ID'] in val_ids]
    assert (len(train),len(val))==(9943,2169)
    diseases=[]
    for base in base_codes:
        exact={e for e,b in exact_to_base.items() if b==base}
        diseases.append({'base_code':base,'mapped_exact_tokens':sorted(exact),'train':summary(train,exact),'validation':summary(val,exact)})
    # Unprefixed forms not in the prior mapping are counted only as a reconciliation aid.
    deviations={}
    for base in ('I40.0','Q21.1'):
        if base not in exact_to_base:
            deviations[base]={name:summary(rows,{base}) for name,rows in [('train',train),('validation',val)]}
    # A patient may have labels on different records, so report co-occurrence at both levels.
    for split,rows in [('train',train),('validation',val)]:
        for d in diseases:
            code=d['base_code']; exact=set(d['mapped_exact_tokens'])
            p1={r['Patient_ID'] for r in rows if tokens(r['ICD-10 code']) & exact}
            p2={r['Patient_ID'] for r in rows if 'Q21.0' in tokens(r['ICD-10 code'])}
            d[split]['patients_with_q210_any_record']=len(p1 & p2)
    # Discovery list only: all I00-I99 and Q20-Q28 tokens, including outside the curated list.
    inventory={}
    for split,rows in [('train',train),('validation',val)]:
        seen={}
        for row in rows:
            for tok in tokens(row['ICD-10 code']):
                match=re.fullmatch(r'(?:\([^)]*\)\s*)?([IQ]\d{2}(?:\.\d+)?)',tok)
                if not match: continue
                base=match.group(1); number=int(base[1:3])
                if not (base[0]=='I' or (base[0]=='Q' and 20<=number<=28)): continue
                v=seen.setdefault(base,{'patients':set(),'records':set(),'tokens':set()})
                v['patients'].add(row['Patient_ID']);v['records'].add(row['ECG_ID']);v['tokens'].add(tok)
        inventory[split]={k:{'patients':len(v['patients']),'records':len(v['records']),'tokens':sorted(v['tokens'])} for k,v in seen.items()}
    extras=[]
    for base in sorted(set(inventory['train'])|set(inventory['validation'])):
        if base in base_codes: continue
        extras.append({'base_code':base,'train':inventory['train'].get(base,{'patients':0,'records':0,'tokens':[]}), 'validation':inventory['validation'].get(base,{'patients':0,'records':0,'tokens':[]})})
    extras.sort(key=lambda x:(-x['validation']['patients'],-x['train']['patients'],x['base_code']))
    out={'other_cardiovascular_code_inventory':extras,'inventory_rule':'regex-normalized I00-I99 and Q20-Q28 deposited codes outside the 16 selected base codes; discovery only, clinical meaning and mapping require review', 'split':'Week 4 seed 42 sorted patient IDs; train and validation only','train_records':len(train),'train_patients':len(train_ids),'validation_records':len(val),'validation_patients':len(val_ids),'reserved_label_counts_used':False,'mapping_source':str(MAPPING.relative_to(ROOT)).replace('\\','/'),'note':'Exact selected source strings, mapped to 16 base-code groups. No presumed disease absence. Age and lead patient counts can overlap.','unmapped_unprefixed_forms':deviations,'diseases':diseases}
    (HERE/'support.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    print('code train_pat train_ecg val_pat val_ecg val ages (<1,1-<5,>=5) val 9/12 patient overlap VSD')
    for d in diseases:
        t=d['train'];v=d['validation'];print(d['base_code'],t['patients'],t['records'],v['patients'],v['records'],[v['ages'][g]['patients'] for g in ('<365d','365-1824d','>=1825d')],[v['leads'][g]['records'] for g in ('9','12')],v['patients_with_q210_any_record'])
    print('unmapped', {k:{sp:(x['patients'],x['records']) for sp,x in v.items()} for k,v in deviations.items()})
if __name__=='__main__':main()
