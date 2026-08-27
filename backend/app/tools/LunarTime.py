from datetime import datetime

from lunar_python import Solar

now_time = datetime.now()
solar = Solar.fromYmd(2026, 5, 23)
lunar = solar.getLunar()



def ConvertLunar(year, month, day):
    solar = Solar.fromYmd(year, month, day)
    lunar = solar.getLunar()
    lunar_time = lunar.toFullString()
    lunar_date = lunar_time[:55]
    return lunar_time, lunar_date


# print(ConvertLunar())
