from dataclasses import dataclass 

@dataclass 
class Request:
    arrival: float
    cached_len: int | None 
    context_len: int
    output_len: int
    ttft: float
    tpot: float
    client_id: int = 0
    thinking_len: int = 0
    predicted_output_len: int | None = None

@dataclass 
class Batch:
    n_scheduled_tokens: list[tuple[int, int]] # request id, n_sch_tokens
    
@dataclass 
class Clock:
    now: float = 0.0
