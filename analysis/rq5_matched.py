"""Select corresponding old/new prompt rows and materialize the released split."""
from pathlib import Path
import hashlib
import pandas as pd
from matching import normalize_text_for_matching
from linguistic_features import add_linguistic_features

ROOT = Path(__file__).resolve().parents[1]
MATCH = ROOT / 'experiments/rq5/matched'
CELL = ['model','train_dataset','train_llm','test_dataset','test_llm']
JOIN = ['text_key','true_label','occurrence']


def text_keys(frame):
    key = frame.text.map(lambda s: hashlib.sha256(normalize_text_for_matching(s).encode()).hexdigest()[:32])
    result = pd.DataFrame({'text_key': key, 'true_label': 1-frame.label.astype(int)})
    result['occurrence'] = result.groupby(JOIN[:2]).cumcount()
    return result


def matched_predictions(original, changed, out):
    manifest = pd.read_csv(MATCH/'split_rows.csv')
    scores = pd.read_csv(MATCH/'scores.csv', float_precision='round_trip').set_index(CELL+['new_row'],verify_integrity=True)
    arms = [[], []]
    linguistics = []
    for (ds,g), group in manifest.groupby(['dataset','llm']):
        new = pd.read_csv(ROOT/f'prompt_change/new_prompt_data/{ds}_{g}_new_prompt.csv', keep_default_na=False)
        if group.new_row.duplicated().any():
            raise ValueError(f'Overlapping new-prompt rows for {ds}/{g}')
        for part, pairs in group.groupby('split'):
            directory = {'train':'training_data','test':'testing_data'}[part]
            rel = Path(directory)/ds/f'{ds}_{part}_{g}.csv'
            old = pd.read_csv(ROOT/rel, keep_default_na=False)
            if pairs.old_row.duplicated().any():
                raise ValueError(f'Duplicate original rows for {rel}')
            left = old.iloc[pairs.old_row].reset_index(drop=True)
            right = new.iloc[pairs.new_row].reset_index(drop=True)
            column = 'keywords' if ds=='xquad' else 'summary'
            new_column = column if column in new else 'summary'
            if not (left[column].equals(right[new_column]) and left.label.equals(right.label)
                    and right.label.tolist()==pairs.raw_label.tolist()
                    and left.text[left.label==1].equals(right.text[right.label==1])):
                raise ValueError(f'Pairing or human text mismatch for {rel}')
            target = out/'rq5_splits'/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            right.to_csv(target,index=False)
            if part!='test':
                continue
            for arm,(data,base,ids,selected) in enumerate([(original,old,pairs.old_row,left),(changed,new,pairs.new_row,right)]):
                subset = data[(data.test_dataset==ds)&(data.test_llm==g)]
                features = add_linguistic_features(selected[selected.label==0], 'text')
                means = features[['AWL','ASW','PSW30']].mean().to_dict()
                linguistics.append(dict(dataset=ds,generator=g,prompt=['original','new'][arm],n=len(features),**means))
                keys = text_keys(base)
                wanted = keys.iloc[ids].copy()
                for cell, predictions in subset.groupby(CELL):
                    block = predictions.copy()
                    if keys.duplicated(JOIN[:2]).any() and list(zip(keys.text_key,keys.true_label))!=list(zip(block.text_key,block.true_label)):
                        raise ValueError(f'Cannot establish duplicate occurrence order for {cell}')
                    block['occurrence'] = block.groupby(JOIN[:2]).cumcount()
                    block = wanted.merge(block,on=JOIN,how='left',sort=False,validate='one_to_one')
                    if block.predicted_label.isna().any():
                        raise ValueError(f'Missing prediction for {cell}')
                    if arm and cell[0] in ('Indic-BERT','RADAR'):
                        block['score'] = scores.loc[cell,'new_score_AI'].loc[ids.to_numpy()].to_numpy()
                    if arm and block.score.isna().any():
                        raise ValueError(f'Missing new-prompt score for {cell}')
                    arms[arm].append(block)
    pd.DataFrame(linguistics).to_csv(out/'rq5_linguistic_means.csv',index=False)
    return tuple(pd.concat(blocks,ignore_index=True) for blocks in arms)
