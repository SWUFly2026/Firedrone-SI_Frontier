"""Fresh, distinct-frame readiness check; not a stationary-person guarantee."""
from runtime_core import same_box


class PersonReadiness:
    def __init__(self, required=3):
        self.required=required
        self.last_sequence=None
        self.previous=None
        self.votes=0

    def update(self,result,now,after,max_age):
        if result is None or not result.usable(now,after,max_age):
            self.previous=None
            self.votes=0
            return False
        if result.frame.sequence==self.last_sequence:
            return False
        self.last_sequence=result.frame.sequence
        if len(result.people)!=1:
            self.previous=None
            self.votes=0
            return False
        box=result.people[0]
        self.votes=self.votes+1 if self.previous is not None and same_box(self.previous,box) else 1
        self.previous=box
        return self.votes>=self.required
