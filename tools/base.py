# tools/base.py
from abc import ABC, abstractmethod
from pydantic import BaseModel, ValidationError
from typing import Type

class ToolError(BaseModel):
    error_type: str
    message: str
        
class BaseTool(ABC):
    name: str
    description: str
    args_schema:  type[BaseModel]
    result_schema:  type[BaseModel]
    
    async def invoke(self, arguments: dict) -> BaseModel | ToolError:
        #  invoke() 中间负责安全检查
        try:
            validated_args = self.args_schema.model_validate(arguments)
        except ValidationError as e:
            return ToolError(
                error_type="validation_error",
                message=str(e), # 可能泄露内部信息
            )
            
        try:
            result =  await self.execute(validated_args)
        except Exception as e:
            return ToolError(
                error_type="execution_error",
                message=str(e), # 可能泄露内部信息
            )
        
        try:
            return self.result_schema.model_validate(result)

        except ValidationError as e:
            return ToolError(
                error_type="result_validation_error",
                message=str(e)
            )
      
    @abstractmethod
    async def execute(self, arguments: BaseModel) -> BaseModel:
        pass

    def schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.args_schema.model_json_schema(),
        }