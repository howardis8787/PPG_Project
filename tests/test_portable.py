"""發行版跨平台入口及資料隔離。"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from experiment_storage import Storage
from experiment_zip import export_experiment, FILES
from analysis_data import load
from serial_reader import ports
from port_picker import probe


class Portable(unittest.TestCase):
    def test_ports(self):
        devices = ["COM3", "COM4", "/dev/cu.usbserial-A", "/dev/cu.usbmodem9", "/dev/ttyUSB0"]
        with patch("serial_reader.list_ports.comports", return_value=[SimpleNamespace(device=p) for p in devices]):
            self.assertEqual(ports(), sorted(devices))

    def test_connection(self):
        with patch("port_picker.open_port") as serial:
            serial.return_value.__enter__.return_value.read.side_effect = [b"boot\n882", b"31,106234\n"]
            probe("COM4")
            serial.assert_called_once_with("COM4")
            serial.return_value.__exit__.assert_called_once()

    def test_export(self):
        with tempfile.TemporaryDirectory(dir=".") as d:
            root = Path(d)/"測試 路徑"
            store = Storage(dict(mode="Fitness", participant_id="P003", session=1),True,root)
            path = store.path
            with self.assertRaises(ValueError):
                export_experiment(path, root)
            store.finish(dict(state="COMPLETED",notes="中文"))
            (path/"other.csv").touch()
            with ZipFile(export_experiment(path,root)) as z:
                self.assertEqual(set(z.namelist()), {store.id+"/"+f for f in FILES})
                z.extractall(root/"回傳")
            item = load(root/"回傳"/store.id)
            self.assertEqual(item["info"]["notes"],"中文")
            self.assertEqual(item["info"]["source"],"simulation")
            (path/"summary.csv").write_text("state\nABORTED\n",encoding="utf-8")
            with self.assertRaises(ValueError):
                export_experiment(path, root)
