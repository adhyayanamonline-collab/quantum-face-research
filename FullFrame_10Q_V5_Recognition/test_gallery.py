"""No camera or real identity data needed."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from recognition import SAMPLES, load_people, save_person, match
from register import Registration


def test_gallery():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"people.json"
        a,b = np.eye(128,dtype=np.float32)[:2]
        display = np.zeros((480,640,3),np.uint8)
        box = (10,30,150,210)
        pipe = SimpleNamespace(net=SimpleNamespace(accepted=1))
        reg = Registration("Demo",pipe)
        with patch("register.save_person",lambda n,s: save_person(n,s,path)), \
             patch("register.monotonic",side_effect=range(100)):
            reg(display,[(box,a)])
            assert not reg.samples
            reg.start()
            pipe.net.accepted = 2
            reg(display,[(box,a),(box,b)])
            assert not reg.samples
            pipe.net.accepted = 1
            reg(display,[(box,a)])
            reg(display,[(box,b)])
            assert len(reg.samples)==1 and not path.exists()
            for _ in range(SAMPLES-1):
                reg(display,[(box,a)])
            assert reg.saved
        people = load_people(path)
        assert match(a,people)==("Demo",1.0)
        assert match(b,people)[0]=="Unknown"
        assert match(a,{"Demo":a,"Similar":a})[0]=="Unknown"
        assert match(a,{})==("Unknown",None)
        try:
            save_person("demo",[b]*SAMPLES,path)
        except ValueError:
            pass
        else:
            raise AssertionError("duplicate name accepted")


if __name__ == "__main__":
    test_gallery()
    print("Temporary gallery tests passed.")
