from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import requests
import json
import pandas as pd
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Optional

app = Flask(__name__, static_folder='static')
CORS(app)

"""
API return 2 kinds of url:
1. current year
2. all year
current year only include the 2025 data, while all year include historical data.
Therefore we always use all year url to get historical data.

"""

WFS_API_URL = (
    "https://portal.csdi.gov.hk/server/services/common/hko_rcd_1634871488130_57930/"
    "MapServer/WFSServer?service=wfs&request=GetFeature&typenames=ALLTEMP&outputFormat=geojson&maxFeatures=10&filter="
    "<Filter><PropertyIsEqualTo><PropertyName>WeatherStationName_en</PropertyName><Literal>'Hong Kong Observatory'</Literal>"
    "</PropertyIsEqualTo></Filter>"
)


LM_STUDIO_API_URL = os.getenv('LMSTUDIO_API_URL')
LMSTUDIO_API_KEY = os.getenv('LMSTUDIO_API_KEY')
MODEL_NAME = "openai/gpt-oss-20b"

def call_lm_studio(payload):
    headers = {'Content-Type': 'application/json'}
    if LMSTUDIO_API_KEY:
        headers['Authorization'] = f'Bearer {LMSTUDIO_API_KEY}'
    resp = requests.post(LM_STUDIO_API_URL, json=payload, headers=headers, timeout=60)
    resp.raise_for_status()
    return resp

def get_csv_url(date_str: str, temp_type: str) -> str:
    """Query WFS once to get the CSV URL for temperature types."""
    resp = requests.get(WFS_API_URL, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    props = data['features'][0]['properties']
    key_map = {
        'max': 'DailyMaximumTemperature_AllYear_url',
        'min': 'DailyMinimumTemperature_AllYear_url',
        'mean': 'DailyMeanTemperature_AllYear_url'
    }
    key = key_map.get(temp_type, 'DailyMeanTemperature_AllYear_url')
    csv_url = props.get(key)
    return csv_url


# Cache CSV downloads to avoid repeated network reads during the same process.
@lru_cache(maxsize=32)
def read_csv_cached(csv_url: str) -> pd.DataFrame:
    return pd.read_csv(csv_url, skiprows=3, on_bad_lines='skip')


def query_csv_value(csv_url: str, date_str: str, value_col: str = 'Value/數值/数值') -> Optional[float]:
    """Return the value at the given date from the CSV or None if not found."""
    df = read_csv_cached(csv_url)
    y, m, d = [int(x) for x in date_str.split('-')]
    df = df[pd.to_numeric(df['Year/年/年'], errors='coerce').notna()]
    df = df.copy()
    df['Year'] = df['Year/年/年'].astype('Int64')
    df['Month'] = df['Month/月/月'].astype('Int64')
    df['Day'] = df['Day/日/日'].astype('Int64')
    row = df[(df['Year'] == y) & (df['Month'] == m) & (df['Day'] == d)]
    if row.empty:
        return None
    return row.iloc[0].get(value_col)

def get_temperature_from_csv(csv_url, date_str):
    df = pd.read_csv(csv_url, skiprows=3, on_bad_lines='skip')
    y, m, d = [int(x) for x in date_str.split('-')]
    
    df = df[pd.to_numeric(df['Year/年/年'], errors='coerce').notna()]

    
    df['Year'] = df['Year/年/年'].astype('Int64')
    df['Month'] = df['Month/月/月'].astype('Int64')
    df['Day'] = df['Day/日/日'].astype('Int64')
    row = df[
        (df['Year'] == y) &
        (df['Month'] == m) &
        (df['Day'] == d)
    ]
    # print(row)
    if row.empty:
        return None
    return row.iloc[0]['Value/數值/数值']

@app.route('/weather', methods=['GET'])
def weather():
    date_str = request.args.get('date')
    temp_type = request.args.get('type', 'mean').lower()

    # print(date_str, temp_type)
    if not date_str:
        try:
            resp = requests.get(
                'https://data.weather.gov.hk/weatherAPI/opendata/weather.php?dataType=rhrread&lang=en',
                timeout=10
            )
            data = resp.json()
            temp = data['temperature']['data'][0]['value']
            humidity = data['humidity']['data'][0]['value']
            rainfall = data['rainfall']['data'][0]['max']
            will_rain = rainfall > 0
            return jsonify({
                'temperature': temp,
                'humidity': humidity,
                'will_rain': will_rain,
                'source_update_time': data.get('updateTime')
            })
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    else:
        try:
            datetime.strptime(date_str, '%Y-%m-%d')
        except ValueError:
            return jsonify({'error': 'Invalid date format, should be YYYY-MM-DD'}), 400
        try:
            csv_url = get_csv_url(date_str, temp_type)
            temp = get_temperature_from_csv(csv_url, date_str)
            if temp is None:
                return jsonify({'error': f'No data found for {date_str}, We only support weather queries up to 2025-11-30'}), 404
            return jsonify({
                'date': date_str,
                f'{temp_type}_temperature': temp
            }), 200
        except Exception as e:
            return jsonify({'error': str(e)}), 500



@app.route('/uv', methods=['GET'])
def uv():
    date_str = request.args.get('date')
    uv_type = request.args.get('type', 'mean').lower()
    if not date_str:
        return jsonify({'error': 'Missing required parameter: date'}), 400
    csv_url = (
        'https://data.weather.gov.hk/weatherAPI/hko_data/csdi/dataset/daily_KP_MAXUV_ALL.csv'
        if uv_type == 'max'
        else 'https://data.weather.gov.hk/weatherAPI/hko_data/csdi/dataset/daily_KP_UV_ALL.csv'
    )
    try:
        val = query_csv_value(csv_url, date_str)
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    if val is None:
        return jsonify({'error': f'No data found for {date_str}, We only support uv queries up to 2025-11-30'}), 404
    return jsonify({'date': date_str, f'{uv_type}_uv_index': val}), 200



@app.route('/cloud', methods=['GET'])
def cloud():
    date_str = request.args.get('date')
    cloud_type = request.args.get('type', 'mean').lower()
    if not date_str:
        return jsonify({'error': 'Missing required parameter: date'}), 400
    csv_url = 'https://data.weather.gov.hk/weatherAPI/hko_data/csdi/dataset/daily_HKO_CLD_ALL.csv'
    try:
        val = query_csv_value(csv_url, date_str)
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    if val is None:
        return jsonify({'error': f'No data found for {date_str}, We only support cloud queries up to 2025-11-30'}), 404
    return jsonify({'date': date_str, f'{cloud_type}_amount_cloud': val}), 200
    
@app.route('/sunshine', methods=['GET'])
def sunshine():
    date_str = request.args.get('date')
    sunshine_type = request.args.get('type', 'total').lower()

    # print(date_str, sunshine_type)
    csv_url = 'https://data.weather.gov.hk/weatherAPI/hko_data/csdi/dataset/daily_KP_SUN_ALL.csv'
   
    if not date_str:
        return jsonify({'error': 'Missing required parameter: date'}), 400
    try:
        val = query_csv_value(csv_url, date_str)
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    if val is None:
        return jsonify({'error': f'No data found for {date_str}, We only support sunshine queries up to 2025-11-30'}), 404
    return jsonify({'date': date_str, f'{sunshine_type}_hour_sunshine': val}), 200
    
@app.route('/rainfall', methods=['GET'])
def rain():
    date_str = request.args.get('date')
    rainfall_type = request.args.get('type', 'total').lower()

    # print(date_str, rain_type)
    csv_url = 'https://data.weather.gov.hk/weatherAPI/hko_data/csdi/dataset/daily_HKO_RF_ALL.csv'
   
    if not date_str:
        return jsonify({'error': 'Missing required parameter: date'}), 400
    try:
        val = query_csv_value(csv_url, date_str)
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    if val is None:
        return jsonify({'error': f'No data found for {date_str}, We only support rainfall queries up to 2025-11-30'}), 404
    return jsonify({'date': date_str, f'{rainfall_type}_rainfall': val}), 200

@app.route('/windspeed', methods=['GET'])
def windspeed():
    date_str = request.args.get('date')
    windspeed_type = request.args.get('type', 'mean').lower()

    # print(date_str, windspeed_type)
    csv_url = 'https://data.weather.gov.hk/weatherAPI/hko_data/csdi/dataset/daily_KP_WSPD_ALL.csv'
   
    if not date_str:
        return jsonify({'error': 'Missing required parameter: date'}), 400
    try:
        val = query_csv_value(csv_url, date_str)
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    if val is None:
        return jsonify({'error': f'No data found for {date_str}, We only support windspeed queries up to 2025-11-30'}), 404
    return jsonify({'date': date_str, f'{windspeed_type}_windspeed': val}), 200

@app.route('/humidity', methods=['GET'])
def humidity():
    date_str = request.args.get('date')
    humidity_type = request.args.get('type', 'mean').lower()

    # print(date_str, humidity_type)
    csv_url = 'https://data.weather.gov.hk/weatherAPI/hko_data/csdi/dataset/daily_HKO_RH_ALL.csv'
   
    if not date_str:
        return jsonify({'error': 'Missing required parameter: date'}), 400
    try:
        val = query_csv_value(csv_url, date_str)
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    if val is None:
        return jsonify({'error': f'No data found for {date_str}, We only support humidity queries up to 2025-11-30'}), 404
    return jsonify({'date': date_str, f'{humidity_type}_humidity': val}), 200

@app.route('/heat', methods=['GET'])
def heat():
    date_str = request.args.get('date')
    heat_type = request.args.get('type', 'mean').lower()

    # print(date_str, heat_type)

    if not date_str:
        return jsonify({'error': 'Missing required parameter: date'}), 400
    csv_url = (
        'https://data.weather.gov.hk/weatherAPI/hko_data/csdi/dataset/daily_KP_MAXHKHI_ALL.csv'
        if heat_type == 'max'
        else 'https://data.weather.gov.hk/weatherAPI/hko_data/csdi/dataset/daily_KP_MEANHKHI_ALL.csv'
    )
    try:
        val = query_csv_value(csv_url, date_str)
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    if val is None:
        return jsonify({'error': f'No data found for {date_str}, We only support heat queries up to 2025-11-30'}), 404
    return jsonify({'date': date_str, f'{heat_type}_heat_index': val}), 200

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/chat', methods=['POST'])
def chat():
    payload = request.get_json(force=True)
    messages = payload.get('messages', [])

    today = datetime.now()
    today_str = today.strftime("%Y-%m-%d")
    weekday_str = today.strftime("%A")  # Monday, Tuesday ...

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": (
                    f"Get weather in Hong Kong. Today is {today_str}, {weekday_str}. "
                    "If date is provided (YYYY-MM-DD), get the weather for that date; "
                    "AI can use today's date to calculate date if needed. "
                    "If you want today's weather, leave 'date' as None. "
                    "If 'type' is not specified, it defaults to 'mean'. "
                    "Type can be mean, max, or min."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "date": {
                            "type": ["string", "null"],
                            "description": "Date to query, format YYYY-MM-DD. Leave as None for today's weather.",
                            "default": None
                        },
                        "type": {
                            "type": "string",
                            "enum": ["mean", "max", "min"],
                            "description": "Type of temperature: mean, max, or min. Defaults to mean if not specified.",
                            "default": "mean"
                        }
                    },
                    "required": []
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "get_uv",
                "description": (
                    f"Get UV (Ultraviolet) Index in Hong Kong. Today is {today_str}, {weekday_str}. "
                    "If date is provided (YYYY-MM-DD), get the uv index for that date; "
                    "AI can use today's date to calculate date if needed. "
                    "If 'type' is not specified, it defaults to 'mean'. "
                    "Type can be mean, max."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "date": {
                            "type": "string",
                            "description": "Date to query, format YYYY-MM-DD.",
                        },
                        "type": {
                            "type": "string",
                            "enum": ["mean", "max"],
                            "description": "Type of uv index: mean, max. Defaults to mean if not specified.",
                            "default": "mean"
                        }
                    },
                    "required": []
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "get_cloud",
                "description": (
                    f"Get amount of cloud in Hong Kong. Today is {today_str}, {weekday_str}. "
                    "If date is provided (YYYY-MM-DD), get the cloud amount for that date; "
                    "AI can use today's date to calculate date if needed. "
                    "If 'type' is not specified, it defaults to 'mean'. "
                    "Type can be mean."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "date": {
                            "type": "string",
                            "description": "Date to query, format YYYY-MM-DD.",
                        },
                        "type": {
                            "type": "string",
                            "enum": ["mean"],
                            "description": "Type of cloud amount: mean. Defaults to mean if not specified.",
                            "default": "mean"
                        }
                    },
                    "required": []
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "get_sunshine",
                "description": (
                    f"Get amount of sunshine in Hong Kong. Today is {today_str}, {weekday_str}. "
                    "If date is provided (YYYY-MM-DD), get the hours of bright sunshine for that date; "
                    "AI can use today's date to calculate date if needed. "
                    "If 'type' is not specified, it defaults to 'total'. "
                    "Type can be total."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "date": {
                            "type": "string",
                            "description": "Date to query, format YYYY-MM-DD.",
                        },
                        "type": {
                            "type": "string",
                            "enum": ["total"],
                            "description": "Type of sunshine amount: total. Defaults to total if not specified.",
                            "default": "total"
                        }
                    },
                    "required": []
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "get_rainfall",
                "description": (
                    f"Get amount of total rainfall in Hong Kong. Today is {today_str}, {weekday_str}. "
                    "If date is provided (YYYY-MM-DD), get the total rainfall for that date; "
                    "AI can use today's date to calculate date if needed. "
                    "If 'type' is not specified, it defaults to 'total'. "
                    "Type can be total."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "date": {
                            "type": "string",
                            "description": "Date to query, format YYYY-MM-DD.",
                        },
                        "type": {
                            "type": "string",
                            "enum": ["total"],
                            "description": "Type of rainfall: total. Defaults to total if not specified.",
                            "default": "total"
                        }
                    },
                    "required": []
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "get_windspeed",
                "description": (
                    f"Get amount of wind speed in Hong Kong. Today is {today_str}, {weekday_str}. "
                    "If date is provided (YYYY-MM-DD), get the wind speed for that date; "
                    "AI can use today's date to calculate date if needed. "
                    "If 'type' is not specified, it defaults to 'mean'. "
                    "Type can be mean."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "date": {
                            "type": "string",
                            "description": "Date to query, format YYYY-MM-DD.",
                        },
                        "type": {
                            "type": "string",
                            "enum": ["mean"],
                            "description": "Type of wind speed amount: mean. Defaults to mean if not specified.",
                            "default": "mean"
                        }
                    },
                    "required": []
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "get_humidity",
                "description": (
                    f"Get amount of humidity in Hong Kong. Today is {today_str}, {weekday_str}. "
                    "If date is provided (YYYY-MM-DD), get the humidity for that date; "
                    "AI can use today's date to calculate date if needed. "
                    "If 'type' is not specified, it defaults to 'mean'. "
                    "Type can be mean."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "date": {
                            "type": "string",
                            "description": "Date to query, format YYYY-MM-DD.",
                        },
                        "type": {
                            "type": "string",
                            "enum": ["mean"],
                            "description": "Type of humidity amount: mean. Defaults to mean if not specified.",
                            "default": "mean"
                        }
                    },
                    "required": []
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "get_heat",
                "description": (
                    f"Get Heat Index in Hong Kong. Today is {today_str}, {weekday_str}. "
                    "If date is provided (YYYY-MM-DD), get the heat index for that date; "
                    "AI can use today's date to calculate date if needed. "
                    "If 'type' is not specified, it defaults to 'mean'. "
                    "Type can be mean, max."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "date": {
                            "type": "string",
                            "description": "Date to query, format YYYY-MM-DD.",
                        },
                        "type": {
                            "type": "string",
                            "enum": ["mean", "max"],
                            "description": "Type of heat index: mean, max. Defaults to mean if not specified.",
                            "default": "mean"
                        }
                    },
                    "required": []
                }
            }
        }
    ]

    initial_payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto"
    }

    try:
        first_resp = call_lm_studio(initial_payload)
        first_result = first_resp.json()
        choices = first_result.get('choices', [])

        if choices:
            msg = choices[0].get('message', {})
            tool_calls = msg.get('tool_calls', [])

            if tool_calls:
                follow_up_messages = messages.copy()

                
                def call_tool(tool_call):
                    tool_name = tool_call['function']['name']
                    args = json.loads(tool_call['function'].get('arguments', '{}'))
                    print(f"[DEBUG] Model tool call arguments: {args}", tool_name) 
                    try:
                        if tool_name == 'get_weather':
                            resp = requests.get('http://localhost:5000/weather', params=args, timeout=30)
                        elif tool_name == 'get_uv':
                            resp = requests.get('http://localhost:5000/uv', params=args, timeout=30)
                        elif tool_name == 'get_cloud':
                            resp = requests.get('http://localhost:5000/cloud', params=args, timeout=30)
                        elif tool_name == 'get_sunshine':
                            resp = requests.get('http://localhost:5000/sunshine', params=args, timeout=30)
                        elif tool_name == 'get_rainfall':
                            resp = requests.get('http://localhost:5000/rainfall', params=args, timeout=30)
                        elif tool_name == 'get_humidity':
                            resp = requests.get('http://localhost:5000/humidity', params=args, timeout=30)
                        elif tool_name == 'get_heat':
                            resp = requests.get('http://localhost:5000/heat', params=args, timeout=30)
                        data = resp.json()
                    except requests.RequestException as e:
                        data = {"error": str(e)}
                    return tool_call, data

                
                with ThreadPoolExecutor() as executor:
                    results = list(executor.map(call_tool, tool_calls))

                
                for tool_call, data in results:
                    assistant_tool_call_message = {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": tool_call.get('id'),
                                "type": "function",
                                "function": {
                                    "name": tool_call['function']['name'],
                                    "arguments": tool_call['function'].get('arguments', '{}')
                                }
                            }
                        ]
                    }

                    tool_result_message = {
                        "role": "tool",
                        "tool_call_id": tool_call.get('id'),
                        "name": tool_call['function']['name'],
                        "content": json.dumps(data)
                    }

                    follow_up_messages.extend([assistant_tool_call_message, tool_result_message])

                
                second_payload = {
                    "model": MODEL_NAME,
                    "messages": follow_up_messages
                }
                final_resp = call_lm_studio(second_payload)
                final_result = final_resp.json()
                return jsonify({
                    'status_code': final_resp.status_code,
                    'result': final_result
                }), final_resp.status_code


        # no tool call
        return jsonify({
            'status_code': first_resp.status_code,
            'result': first_result
        }), first_resp.status_code

    except requests.RequestException as e:
        return jsonify({'error': 'Request to LM Studio failed', 'details': str(e)}), 502

if __name__ == '__main__':
    port = int(os.getenv('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)