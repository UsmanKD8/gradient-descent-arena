"""Smoke-test all six tabs on every preset and default custom surface."""
from streamlit.testing.v1 import AppTest

at = AppTest.from_file("app.py", default_timeout=90).run()
for name in ["Himmelblau", "Bowl", "Saddle", "Rosenbrock", "Custom f(x, y)"]:
    if at.sidebar.selectbox[0].value != name:
        at.sidebar.selectbox[0].select(name).run()
    assert not at.exception and not at.error, name
    assert len(at.tabs) == 6, name
    print(name, "- all six tabs rendered")
print("5 surface UI checks passed.")
