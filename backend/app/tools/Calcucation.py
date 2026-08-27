import requests

headers = {
    'Accept': 'application/json, text/plain, */*',
    'Accept-Language': 'zh-CN,zh;q=0.9',
    'Connection': 'keep-alive',
    'Origin': 'https://pcbz.iwzwh.com',
    'Referer': 'https://pcbz.iwzwh.com/',
    'Sec-Fetch-Dest': 'empty',
    'Sec-Fetch-Mode': 'cors',
    'Sec-Fetch-Site': 'cross-site',
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/148.0.0.0 Safari/537.36',
    'sec-ch-ua': '"Chromium";v="148", "Google Chrome";v="148", "Not/A)Brand";v="99"',
    'sec-ch-ua-mobile': '?0',
    'sec-ch-ua-platform': '"Windows"',
}

# response = requests.get(
#     'https://bzapi4.iwzbz.com/getbasebz8.php?d=2007-06-08%2016:00:00&s=1&today=2026-5-30%2016:34:3&vip=0&userguid=&yzs=0',
#     headers=headers,
# )
from datetime import datetime

today_date = datetime.now().strftime("%Y-%m-%d")
# print(today_date)

today_hour = datetime.now().strftime("%H:%M:%S")


# print(today_hour)


def BaziResult(gender, birth_day, birth_hour):
    gender_dict = {"男": 1,
                   "女": 0}

    response = requests.get(
        'https://bzapi4.iwzbz.com/getbasebz8.php?d={}%20{}&s={}&today={}%20{}:3&vip=0&userguid=&yzs=0'.format(birth_day,
                                                                                                              birth_hour,
                                                                                                              gender_dict[
                                                                                                                  gender],
                                                                                                              today_date,
                                                                                                              today_hour),
        headers=headers,
    )
    res = response.json()
    bz = res.get('bz')
    # print(bz)
    # shensha = res.get('szshensha')
    # print(shensha)
    shensha = res.get('szshensha')
    dayun = res.get('dayun')
    qiyunsui = res.get("qiyunsui")
    jiaoyun = res.get("jiaoyun")
    final = []
    for i in range(0, 8, 2):
        final.append(bz[str(i)] + bz[str(i + 1)])
    for index in range(len(final)):
        final[index] = str(final[index]) + str(shensha[index])

    return {
        "four_pillars": final,
        "year_pillar": final[0],
        "month_pillar": final[1],
        "day_pillar": final[2][:2],
        "hour_pillar": final[3][:2],
        "dayun": dayun,
        "qiyunsui": qiyunsui,
        "jiaoyun": jiaoyun,
    }
