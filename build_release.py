"""以明確清單建立乾淨發行包，不走訪研究資料夾。"""
import re
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
NAME = "PPG_Project_Release_v1.3"
FILES = """hybrid.py hybrid_gui.py dashboard.py run_dashboard.command run_dashboard.bat tests/test_hybrid.py
strategy.py strategy_gui.py tests/test_strategy.py run_strategy.bat run_strategy.command
ml_gui.py ml_pipeline.py ml_signals.py ml_models.py tests/test_ml.py run_ml.bat run_ml.command
README.md README_組員版.md requirements.txt
analysis_data.py analysis_gui.py analysis_library.py analysis_report.py
experiment.py experiment_comparison.py experiment_gui.py experiment_storage.py experiment_zip.py
frequency_analysis.py live_recovery.py plot_ppg.py ppg_monitor.py read_ppg.py
recovery_analysis.py recovery_fitting.py serial_reader.py signal_processing.py
simulation_dataset.py statistical_analysis.py port_picker.py portable.py
build_release.py install.py install_mac.command install_windows.bat
run_analysis.bat run_experiment.bat run_monitor.bat
run_analysis.command run_experiment.command run_monitor.command
decision.py decision_gui.py pushup8.py pushup8_gui.py pushup8_replay.py running8.py run_ml_strategy.command tests/test_running8.py tests/test_decision.py tests/test_pushup8.py
tests/__init__.py tests/test_baseline.py tests/test_contact.py tests/test_frequency.py
tests/test_library.py tests/test_live_recovery.py tests/test_phase1.py tests/test_phase2.py
tests/test_phase3.py tests/test_portable.py""".split()


def build():
    dest = ROOT/(NAME+".zip")
    with ZipFile(dest,"w",ZIP_DEFLATED) as z:
        for d in ["data/reconstructed","outputs/fitness3d","data/public","data/hardware","data/fitness","data/running","data/simulation","analysis","exports"]:
            z.writestr(f"{NAME}/{d}/", b"")
        for name in FILES:
            p = ROOT/name
            assert p.resolve() == p and p.is_file()
            target = NAME+"/"+name
            if name in ("plot_ppg.py","read_ppg.py"):
                # 只調整發行副本，保留原始硬體程式。
                s = re.sub(r'^PORT = "/dev/[^"]+"$', 'from port_picker import choose_port\nPORT = choose_port()\nif not PORT:\n    raise SystemExit(0)',p.read_text(encoding="utf-8"),flags=re.M)
                z.writestr(target,s)
            else:
                z.write(p,target)
    return dest


if __name__=="__main__":
    print(build())
