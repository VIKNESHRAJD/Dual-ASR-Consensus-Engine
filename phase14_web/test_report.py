from test_engine import d,a,e,u,x
from report_ui import render_html,agreement
assert agreement(d['entities'])[0] < 100
assert agreement(a['entities'])[0] == 100
assert agreement({'whisper':[],'wav2vec':[]})[0] is None
assert 'Clinical safety percentage: not established' in render_html(a)
assert 'ABSTAIN' in render_html(d)
assert 'N/A' in render_html(u)
assert '&lt;script&gt;' in render_html(x) and '<script>' not in render_html(x)
assert 'https://' not in render_html(d)
print('8/8 report checks passed')
