"""Structured native failures remain distinct from transport/runtime errors."""


class NativePlanningFailure(RuntimeError):
    def __init__(self, result):
        self.result = result
        super().__init__('cuRobo arm planning failed: '+str(result))
