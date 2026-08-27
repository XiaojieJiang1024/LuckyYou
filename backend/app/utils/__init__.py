from zoneinfo import ZoneInfo
from datetime import datetime

tz = ZoneInfo("Asia/Shanghai")
now = datetime.now(tz)


from .get_logger import get_logger
logger = get_logger()