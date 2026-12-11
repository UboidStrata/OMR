"""Apply the teammate's six treatments to the source-validated cfg registry.

The 224-row documented-constant inventory and the executable cfg registry have
different scopes. This module does not claim the former has 224 wired knobs.
"""
from .parameters import PARAMETERS,catalogue

TREATMENTS={
    "T1":"Benchmark or logging definition: freeze inside a study",
    "T2":"Measurement/belief calibration: estimate on declared calibration data",
    "T3":"Detector design: select on nominal false-alarm/delay evidence",
    "T4":"Policy preference: tune against predeclared mission outcomes",
    "T5":"Mechanism/research arm: compare under equal surrounding conditions",
    "T6":"Shared safeguard/controller: hold identical across comparison arms",
}


def treatment(key):
    spec=PARAMETERS[key]
    if key in ("v_max","monitor_actions_enabled"):return "T1"
    if key == "energy_model":return "T2"
    if key == "information_mode":return "T5"
    if spec.group == "repair":return "T6"
    if key in ("slip_sigma","att_sigma_deg"):return "T2"
    if key in ("h","h_slip","h_att","h_map","k","monitor_arming_s"):return "T3"
    if spec.group in ("observation","belief"):return "T2"
    if spec.group in ("mobility","geometry","controller","contract"):return "T6"
    if spec.group in ("mechanism","revision"):return "T5"
    return "T4"


def inventory():
    return [dict(row,treatment=treatment(row["key"]),treatment_reason=TREATMENTS[treatment(row["key"])])
            for row in catalogue()]


def check_search(keys,allowed=("T4",)):
    if set(keys)-set(PARAMETERS):raise ValueError("Unknown cfg setting in search")
    unknown=set(allowed)-set(TREATMENTS)
    if unknown:raise ValueError("Unknown treatment categories: "+", ".join(sorted(unknown)))
    bad={key:treatment(key) for key in keys if treatment(key) not in allowed}
    if bad:raise ValueError("Search contains settings outside declared treatments: "+str(bad))
