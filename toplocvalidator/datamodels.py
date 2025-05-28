from pydantic import BaseModel


class GroupValidationRequest(BaseModel):
    file_shas: list[str]
    group_id: str
    file_number: int
    group_size: int
