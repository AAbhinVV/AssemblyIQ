from pathlib import Path
from streamlit.testing.v1 import AppTest

def test_demo_inspection_ui():
    at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py')).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    assert [m.value for m in at.metric] == ['4','3','1','0','0']

def test_changed_settings_hide_stale_results():
    at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py')).run()
    at.button[0].click().run()
    assert len(at.metric)==5
    at.slider[0].set_value(.19).run()
    assert not at.exception
    assert len(at.metric)==0
    assert any('settings changed' in w.value for w in at.warning)
