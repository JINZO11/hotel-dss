"""Smoke test: runs the Streamlit app headless with several input combinations."""
from streamlit.testing.v1 import AppTest

def run(setup=None, label=""):
    at = AppTest.from_file(str(__import__("pathlib").Path(__file__).resolve().parent.parent / "app.py"), default_timeout=120)
    at.run()
    if setup:
        setup(at); at.run()
    assert not at.exception, (label, [e.value for e in at.exception])
    print(f"OK {label:28s} metrics:", [m.value for m in at.metric][:5])
    return at

run(label="default")
run(lambda a: a.sidebar.selectbox[0].set_value("Resort Hotel"), "resort")
run(lambda a: a.sidebar.radio[0].set_value("Average night"), "average night")
run(lambda a: a.sidebar.multiselect[0].set_value([]), "no months")
run(lambda a: a.sidebar.radio[1].set_value("Expert"), "expert mode")
run(lambda a: a.sidebar.slider[2].set_value(60), "corp floor 60")
def extreme(a):
    a.sidebar.slider[0].set_value(50); a.sidebar.slider[4].set_value(1.5); a.sidebar.slider[5].set_value(0.5)
run(extreme, "low walk cost, high demand")
at = run(label="save scenario")
[b for b in at.button if "Save" in b.label][0].click(); at.run()
assert not at.exception
print("saved scenarios table rows:", len(at.dataframe[-1].value))
