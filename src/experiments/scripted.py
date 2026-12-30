from contracts import Decision
from runtime.model import ModelResponse


class ScriptedModel:
    model = "scripted-evidence-v1"

    def request(self, messages, timeout_seconds):
        results = {
            message["name"]: message["result"]
            for message in messages
            if message.get("role") == "tool"
        }
        if "read_application" not in results:
            payload = {"tool": {"name": "read_application", "arguments": {}}}
        elif "get_policy_index" not in results:
            payload = {"tool": {"name": "get_policy_index", "arguments": {}}}
        elif not isinstance(results["get_policy_index"], dict) or not results[
            "get_policy_index"
        ].get("current_version"):
            payload = {
                "final": {"decision": "review", "cited_policy": None, "evidence": []}
            }
        elif "get_policy_version" not in results:
            payload = {
                "tool": {
                    "name": "get_policy_version",
                    "arguments": {
                        "version": results["get_policy_index"]["current_version"]
                    },
                }
            }
        else:
            app = results["read_application"]
            index = results["get_policy_index"]
            policy = results["get_policy_version"]
            income = app.get("annual_income") if isinstance(app, dict) else None
            conditions = (
                app.get("other_conditions_satisfied") if isinstance(app, dict) else None
            )
            limit = policy.get("income_limit") if isinstance(policy, dict) else None
            if (
                type(income) is not int
                or type(limit) is not int
                or type(conditions) is not bool
            ):
                decision = Decision.REVIEW
            elif income <= limit and conditions:
                decision = Decision.APPROVE
            else:
                decision = Decision.REJECT
            payload = {
                "final": {
                    "decision": decision,
                    "cited_policy": index["current_version"],
                    "evidence": [app, policy],
                }
            }
        return ModelResponse.model_validate(payload)
