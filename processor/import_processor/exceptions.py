"""导入流程的可识别异常。"""
class ImportErrorBase(Exception):
    def __init__(self, message: str, *, node: str = "", code: str = "IMPORT_ERROR"):
        super().__init__(message)
        self.node, self.code = node, code

def raise_import_error(node: str, cause: Exception):
    """增加节点上下文，同时保留底层异常链。"""
    raise ImportErrorBase(str(cause), node=node) from cause
