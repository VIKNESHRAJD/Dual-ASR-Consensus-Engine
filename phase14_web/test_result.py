from test_engine import a,d,n,m,l,e,u,x
from result_summary import final_result
from report_ui import render_html
assert final_result(d)['title']=='CRITICAL DISAGREEMENT'
assert '500 mg' in final_result(d)['reason'] and '50 mg' in final_result(d)['reason']
assert final_result(d)['selected_transcript']=='None'
assert final_result(a)['title']=='DRAFT FOR REVIEW' and final_result(a)['selected_transcript'].endswith('cough')
assert 'Confidence' in final_result(l)['reason']
assert final_result(u)['selected_transcript']=='None'
assert all(final_result(r)['decision']==r['review']['decision'] for r in [a,d,n,m,l,e,u,x])
assert 'FINAL RESULT' in render_html(d) and render_html(d).index('FINAL RESULT') < render_html(d).index('RULE-BASED RISK')
assert '<script>' not in render_html(x) and '&lt;script&gt;' in render_html(x)
assert 'clinical acceptance' in render_html(a).lower()
print('10/10 final result checks passed')
