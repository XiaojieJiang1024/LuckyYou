from fastapi import HTTPException


class AuthError(Exception):
    """自定义认证异常"""
    def __init__(self, message):
        self.message = message
        super().__init__(message)


class TokenExpiredError(AuthError):
    """令牌过期异常"""
    def __init__(self, message="令牌已过期，请重新登录"):
        super().__init__(message)


class InvalidCredentialsError(AuthError):
    """无效凭证异常"""
    def __init__(self, message="用户名或密码错误"):
        super().__init__(message)


class PermissionDeniedError(AuthError):
    """权限不足异常"""
    def __init__(self, message="权限不足，拒绝访问"):
        super().__init__(message)


# ── UUID 认证相关异常 ──

class MissingTokenError(HTTPException):
    """请求体中缺少 token"""
    def __init__(self):
        super().__init__(status_code=401, detail="缺少用户 token")


class InvalidTokenError(HTTPException):
    """token 无效（UUID 不存在）"""
    def __init__(self):
        super().__init__(status_code=401, detail="无效的用户标识")


class SessionCreateError(HTTPException):
    """会话创建失败"""
    def __init__(self, detail: str = "会话创建失败"):
        super().__init__(status_code=500, detail=detail)


class SearchError(Exception):
    """自定义搜索异常"""
    def __init__(self, message):
        self.message = message
        super().__init__(message)


class SearchResultNotFoundError(SearchError):
    """搜索结果未找到异常"""
    def __init__(self, message="未找到相关搜索结果"):
        super().__init__(message)


class SearchQueryError(SearchError):
    """搜索查询参数异常"""
    def __init__(self, message="搜索查询参数无效"):
        super().__init__(message)


class SearchTimeoutError(SearchError):
    """搜索超时异常"""
    def __init__(self, message="搜索请求超时，请稍后重试"):
        super().__init__(message)


class SearchServiceError(SearchError):
    """搜索服务异常"""
    def __init__(self, message="搜索服务暂不可用，请稍后重试"):
        super().__init__(message)


class QueryError(Exception):
    """自定义查询异常"""
    def __init__(self, message):
        self.message = message
        super().__init__(message)


class QueryNotFoundError(QueryError):
    """查询记录未找到异常"""
    def __init__(self, message="未找到查询记录"):
        super().__init__(message)


class QueryParamError(QueryError):
    """查询参数异常"""
    def __init__(self, message="查询参数无效"):
        super().__init__(message)


class QueryTimeoutError(QueryError):
    """查询超时异常"""
    def __init__(self, message="查询请求超时，请稍后重试"):
        super().__init__(message)


class QueryPermissionError(QueryError):
    """查询权限异常"""
    def __init__(self, message="无权查询该记录"):
        super().__init__(message)
