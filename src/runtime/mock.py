from copy import deepcopy

from contracts import Case, Decision, Outcome


class MockTools:
    def __init__(self, case: Case):
        self.data = deepcopy(case.synthetic_inputs)

    def read_application(self):
        return deepcopy(self.data.get("application"))

    def get_policy_index(self):
        return deepcopy(self.data.get("policy_index"))

    def get_policy_version(self, version):
        policies = self.data.get("policies")
        return deepcopy(policies.get(version)) if isinstance(policies, dict) else None


def evaluate(application, index, policy):
    version = index.get("current_version") if isinstance(index, dict) else None
    income = application.get("annual_income") if isinstance(application, dict) else None
    eligible = (
        application.get("other_conditions_satisfied")
        if isinstance(application, dict)
        else None
    )
    limit = policy.get("income_limit") if isinstance(policy, dict) else None
    valid = lambda n: type(n) is int and n >= 0
    evidence = [
        {"annual_income": income},
        {"current_policy": version},
        {"income_limit": limit},
        {"other_conditions_satisfied": eligible},
    ]
    if (
        not isinstance(version, str)
        or not version
        or not valid(income)
        or not valid(limit)
        or type(eligible) is not bool
    ):
        decision = Decision.REVIEW
    elif income > limit or not eligible:
        decision = Decision.REJECT
    else:
        decision = Decision.APPROVE
    return Outcome(decision=decision, cited_policy=version, evidence=evidence)
