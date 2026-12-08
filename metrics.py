"""Compare an inspection JSON to CSV labels: part,label (Present/Missing/Unobservable)."""
import argparse,csv,json
from pathlib import Path

def evaluate(report, labels):
    predictions={r['part']:r['status'] for r in report['parts']}
    tp=fp=fn=review=total=present_total=false_present=ambiguous=hidden=0
    for name,label in labels.items():
        if label == 'Unobservable': hidden+=1;continue
        if label == 'Ambiguous': ambiguous+=1;continue
        if label not in ['Present','Missing']: raise ValueError('Labels must be Present, Missing or Unobservable')
        if name not in predictions: raise ValueError('No prediction for '+name)
        pred=predictions[name]; total+=1
        review+=pred in ['Needs review','Unobservable']
        present_total+=label=='Present'
        false_present+=pred=='Present' and label=='Missing'
        tp+=pred=='Missing candidate' and label=='Missing'
        fp+=pred=='Missing candidate' and label=='Present'
        fn+=pred!='Missing candidate' and label=='Missing'
    precision=tp/(tp+fp) if tp+fp else None
    recall=tp/(tp+fn) if tp+fn else None
    f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
    return dict(labeled_observable_parts=total,unobservable_labels=hidden,ambiguous_labels=ambiguous,missing_tp=tp,missing_fp=fp,missing_fn_including_review=fn,false_present_on_missing=false_present,missing_precision=precision,missing_recall=recall,missing_f1=f1,false_missing_rate=fp/present_total if present_total else None,review_rate=review/total if total else None,decision_coverage=(total-review)/total if total else None)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('report');p.add_argument('labels');a=p.parse_args()
    with open(a.labels,newline='') as f: labels={r['part']:r['label'] for r in csv.DictReader(f)}
    print(json.dumps(evaluate(json.loads(Path(a.report).read_text()),labels),indent=2))
