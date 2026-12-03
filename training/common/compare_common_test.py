"""One table/figures for automatic predictions on exactly the same shuffled input set."""
import argparse,csv,json,hashlib,html
from pathlib import Path
import numpy as np
import pandas as pd
from common_multilabel_metrics import score_common
def rows(p):
    with Path(p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def main():
    p=argparse.ArgumentParser();p.add_argument('--answers',required=True);p.add_argument('--inputs',required=True);p.add_argument('--prediction',action='append',required=True,help='model_name=predictions.jsonl');p.add_argument('--out',required=True);a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);answers=rows(a.answers);inputs=rows(a.inputs);expected={r['sample_id']:r['sha256_wav'] for r in inputs}
    assert set(expected)=={r['sample_id'] for r in answers};reports={};summary=[];groups=[]
    for pair in a.prediction:
        name,path=pair.split('=',1);pred=[json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines()];mapping={r['sample_id']:r for r in pred}
        assert len(pred)==len(mapping)==len(expected) and set(mapping)==set(expected),name
        assert [r['sample_id'] for r in pred]==[r['sample_id'] for r in inputs],'All models must preserve the same shuffled order'
        assert all(r['sha256_wav']==expected[r['sample_id']] for r in pred)
        y=np.zeros((len(answers),7),int);pp=y.copy();ood=[];flags=[];scores=[]
        for i,r in enumerate(answers):
            q=mapping[r['sample_id']];labels=q['labels'];assert len(labels)==len(set(labels))==q['predicted_count'] and all(isinstance(j,int) and 0<=j<7 for j in labels)
            y[i,json.loads(r['labels'])]=1;pp[i,labels]=1;ood.append(bool(int(r['has_ood'])));flags.append(q['ood_flag']);scores.append(q['ood_score'])
        supported=all(f is not None for f in flags);assert supported or all(f is None for f in flags)
        r=score_common(y,np.array(ood),pp,np.array(flags) if supported else None,np.array(scores) if supported else None);reports[name]=r;k=r['known_only_auto']
        record=dict(model=name,n_all=len(pred),exact_known_auto_pct=100*k['exact'],count_accuracy_known_pct=100*k['count_accuracy'],balanced_exact_1_2_3_pct=100*k['balanced_exact_1_2_3'],balanced_count_accuracy_pct=100*k['balanced_count_accuracy_1_2_3'],f1_micro_known_pct=100*k['f1_micro'])
        for count in [1,2,3]:record.update({f'exact_auto_{count}_pct':100*k[f'cardinality_{count}']['exact'],f'count_accuracy_{count}_pct':100*k[f'cardinality_{count}']['count_accuracy']})
        record.update(ood_recall_pct=100*r['ood']['unknown_recall'] if supported else None,known_false_ood_pct=100*r['ood']['known_false_positive_rate'] if supported else None,open_set_gated_exact_pct=100*r['ood']['open_set_gated']['exact'] if supported else None,strict_joint_labels_ood_pct=100*r['ood']['strict_joint_accuracy'] if supported else None)
        summary.append(record)
        groups.extend(dict(model=name,labels=' + '.join(g['labels']),n=g['n'],exact_pct=100*g['exact'],count_accuracy_pct=100*g['count_accuracy']) for g in k['groups'])
        (out/f'{name}_metrics.json').write_text(json.dumps(r,indent=2),encoding='utf-8')
    table=pd.DataFrame(summary);group=pd.DataFrame(groups);table.to_csv(out/'SO_SANH_TU_DONG.csv',index=False,encoding='utf-8-sig');group.to_csv(out/'63_NHOM_TU_DONG.csv',index=False,encoding='utf-8-sig')
    with pd.ExcelWriter(out/'TEST_CHUNG_TAT_CA_SO_LIEU.xlsx',engine='openpyxl') as w:
        table.to_excel(w,sheet_name='Automatic comparison',index=False);group.to_excel(w,sheet_name='63 groups',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(11,4));positions=np.arange(3);width=.8/max(1,len(summary))
    for j,r in enumerate(summary):
        axs[0].bar(positions-.4+width*(j+.5),[r[f'exact_auto_{k}_pct'] for k in [1,2,3]],width,label=r['model'])
        axs[1].bar(positions-.4+width*(j+.5),[r[f'count_accuracy_{k}_pct'] for k in [1,2,3]],width,label=r['model'])
    for ax,title in zip(axs,['Exact labelset (automatic count)','Target-label count accuracy']):
        ax.set(xticks=positions,xticklabels=['Single','Pair','Triple'],ylim=(0,105),ylabel='%',title=title);ax.legend()
    fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(out/f'TU_DONG_EXACT_COUNT.{ext}',bbox_inches='tight')
    plt.close(fig)
    parts=['<meta charset="utf-8"><style>body{font:16px Arial;max-width:1400px;margin:30px auto}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:6px}pre{white-space:pre-wrap}</style><h1>Test chung — tự dự đoán nhãn và số nhãn</h1>',
      '<p>Tất cả mô hình phải nhận cùng6091mẫu cùng thứ tự, không truyền số nhãn thật vào decoder. Không báo Known/oracle làm kết quả chính. Exact đúng đủ nhãn tự kéo theo đúng số nhãn; count accuracy có thể cao dù đoán sai tên lớp. Các chỉ số còn được tách theo số nhãn thật CHỈ khi chấm điểm.</p>',
      '<p>Gồm331đơn+2100đôi+3500ba+160pureOOD. Khi pureOOD có known_label_count=0, điều này chỉ nghĩa không có nhãn đích trong7lớp, không phải không có âm thanh. OOD là cờ riêng, không dự đoán được tên/số sự kiện lạ.</p>',
      '<p>Raw classification giữ nhãn khi OOD chỉ cảnh báo. Open-set-gated là chính sách so sánh RIÊNG: bỏ nhãn khi bộ dò tự dự đoán OOD, không dùng đáp án. Không trộn hai chính sách hoặc lấy điểm cao hơn theo test. App hiện dùng cảnh báo, không tự từ chối.</p>',
      '<p><b>Giới hạn:</b>Test cũ tái đóng gói, không là holdout mới. Nguồn được dùng lại giữa các mix, các mẫu không độc lập hoàn toàn.20loạiOOD giống nhau giữa phát triển/test, khác bản ghi; chưa đánh giá loạiunknown mới hay mixed known+unknown. So sánh chung đầu vào không biến pretrainedBEATs vàCNNfromscratch thành thực nghiệm kiểm soát chỉ khác kiến trúc.</p>',
      '<p><b>Trạng thái:</b>'+('Đã có đủ ba mô hình.' if len(summary)>=3 else 'Mới có kết quả một phần; CNNđa nhãn phải train xong và nộp đủ dự đoán trước khi kết luận so sánh3môhình.')+'</p>',table.to_html(index=False,float_format=lambda v:f'{v:.3f}'),'<img style="max-width:100%" src="TU_DONG_EXACT_COUNT.png">',group.to_html(index=False,float_format=lambda v:f'{v:.3f}')]
    (out/'BAO_CAO_TEST_CHUNG.html').write_text('\n'.join(parts),encoding='utf-8')
    print(table.to_string(index=False))
if __name__=='__main__':main()
