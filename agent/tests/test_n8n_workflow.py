import json
from pathlib import Path

WF = Path(__file__).resolve().parents[1] / "n8n_workflow.json"


def _wf():
    return json.loads(WF.read_text(encoding="utf-8"))


def test_workflow_is_valid_json_with_unique_named_nodes():
    wf = _wf()
    names = [n["name"] for n in wf["nodes"]]
    assert len(names) == len(set(names))
    for n in wf["nodes"]:
        assert {"id", "name", "type", "typeVersion", "position", "parameters"} <= n.keys()


def test_connections_point_to_existing_nodes():
    wf = _wf()
    names = {n["name"] for n in wf["nodes"]}
    for src, outs in wf["connections"].items():
        assert src in names
        for branch in outs["main"]:
            for link in branch:
                assert link["node"] in names


def test_triggers_flow_through_agent_then_ablation_then_pareto():
    wf = _wf()
    by_name = {n["name"]: n for n in wf["nodes"]}
    nxt = {src: outs["main"][0][0]["node"] for src, outs in wf["connections"].items()}
    triggers = [n for n in wf["nodes"] if n["type"].endswith(("manualTrigger", "scheduleTrigger"))]
    assert len(triggers) == 2
    for t in triggers:
        chain, node = [], t["name"]
        while node in nxt:
            node = nxt[node]
            chain.append(by_name[node]["parameters"]["command"])
        assert len(chain) == 3
        assert r"agent\agent.py --no-post" in chain[0]
        assert r"agent\make_ablation.py" in chain[1]
        assert r"agent\pareto.py" in chain[2]
