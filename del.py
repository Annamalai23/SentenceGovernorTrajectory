class TrajectoryGovernor:
    def __init__(self, embedding_model, anchor_threshold=0.7):
        self.anchor = None
        self.history = []
        self.embed = embedding_model
        
    def anchor_intent(self, user_request: str, constraints: list[str]):
        self.anchor = self.embed(f"{user_request} :: {' '.join(constraints)}")
        
    def check_step(self, agent_state: str, planned_action: str) -> GovernorVerdict:
        current_vec = self.embed(f"{agent_state} -> {planned_action}")
        drift = 1 - cosine_similarity(self.anchor, current_vec)
        
        if drift > 0.9:
            return Verdict.ROLLBACK
        elif drift > 0.7:
            return Verdict.ESCALATE_HUMAN
        elif drift > 0.4:
            return Verdict.FORCE_REPLAN
        elif drift > 0.2:
            return Verdict.COURSE_CORRECT
        return Verdict.PASS
