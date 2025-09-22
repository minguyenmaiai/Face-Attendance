import os.path
from datetime import datetime
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

# Cấu hình quyền truy cập
SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]
SPREADSHEET_ID = "1TZwf_9RPh5rcr9X-nMEeumGV-eH09NQraFOeVH52eXY"  # Thay đúng ID

def get_credentials():
    creds = None
    if os.path.exists("token.json"):
        creds = Credentials.from_authorized_user_file("token.json", SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file("credentials.json", SCOPES)
            creds = flow.run_local_server(port=0)
        with open("token.json", "w") as token:
            token.write(creds.to_json())
    return creds

def create_new_sheet(service, title):
    """Tạo sheet mới, ghi tiêu đề, định dạng và kẻ khung viền A1:F1"""
    # Tạo sheet mới
    requests = [{
        "addSheet": {
            "properties": {
                "title": title
            }
        }
    }]
    response = service.spreadsheets().batchUpdate(
        spreadsheetId=SPREADSHEET_ID,
        body={"requests": requests}
    ).execute()
    print(f" Đã tạo sheet mới: {title}")

    # Lấy sheetId để định dạng
    sheet_id = response['replies'][0]['addSheet']['properties']['sheetId']

    # Ghi dòng tiêu đề A1:F1
    headers = [["ID", "Name", "Gender", "Date", "Time In", "Time Out"]]
    service.spreadsheets().values().update(
        spreadsheetId=SPREADSHEET_ID,
        range=f"{title}!A1:F1",
        valueInputOption='USER_ENTERED',
        body={"values": headers}
    ).execute()

    # Định dạng tiêu đề
    format_request = {
        "repeatCell": {
            "range": {
                "sheetId": sheet_id,
                "startRowIndex": 0,
                "endRowIndex": 1,
                "startColumnIndex": 0,
                "endColumnIndex": 6
            },
            "cell": {
                "userEnteredFormat": {
                    "backgroundColor": {"red": 0.9, "green": 0.9, "blue": 0.9},
                    "horizontalAlignment": "CENTER",
                    "textFormat": {"bold": True}
                }
            },
            "fields": "userEnteredFormat(backgroundColor,textFormat,horizontalAlignment)"
        }
    }

    # Kẻ viền ô A1:F1
    border_request = {
        "updateBorders": {
            "range": {
                "sheetId": sheet_id,
                "startRowIndex": 0,
                "endRowIndex": 1,
                "startColumnIndex": 0,
                "endColumnIndex": 6
            },
            "top": {"style": "SOLID", "width": 1, "color": {"red": 0, "green": 0, "blue": 0}},
            "bottom": {"style": "SOLID", "width": 1, "color": {"red": 0, "green": 0, "blue": 0}},
            "left": {"style": "SOLID", "width": 1, "color": {"red": 0, "green": 0, "blue": 0}},
            "right": {"style": "SOLID", "width": 1, "color": {"red": 0, "green": 0, "blue": 0}},
            "innerHorizontal": {"style": "SOLID", "width": 1, "color": {"red": 0, "green": 0, "blue": 0}},
            "innerVertical": {"style": "SOLID", "width": 1, "color": {"red": 0, "green": 0, "blue": 0}}
        }
    }

    # Gửi request định dạng
    service.spreadsheets().batchUpdate(
        spreadsheetId=SPREADSHEET_ID,
        body={"requests": [format_request, border_request]}
    ).execute()

    print(f" Đã định dạng và kẻ viền dòng tiêu đề A1:F1 trong sheet '{title}'")

def update_google_sheet(attendance_row):
    #Ghi 1 dòng dữ liệu điểm danh vào Google Sheet theo ngày
    creds = get_credentials()
    try:
        service = build("sheets", "v4", credentials=creds)

        # Lấy ngày hiện tại làm tên sheet (VD: "10-07-2025")
        today = datetime.now().strftime("%d-%m-%Y")

        # Kiểm tra nếu sheet chưa tồn tại thì tạo mới
        sheets = service.spreadsheets().get(spreadsheetId=SPREADSHEET_ID).execute().get("sheets", [])
        sheet_titles = [s["properties"]["title"] for s in sheets]
        if today not in sheet_titles:
            create_new_sheet(service, today)

        sheet = service.spreadsheets()

        # Tìm dòng trùng ID + Date → cập nhật Time Out
        range_read = f"{today}!A2:F"
        existing = sheet.values().get(
            spreadsheetId=SPREADSHEET_ID, range=range_read
        ).execute().get("values", [])

        student_id = attendance_row[0]
        date_str = attendance_row[3]

        for i, row in enumerate(existing):
            if len(row) >= 4 and row[0] == student_id and row[3] == date_str:
                row_index = i + 2  # vì A2 là dòng đầu tiên
                update_range = f"{today}!F{row_index}"
                sheet.values().update(
                    spreadsheetId=SPREADSHEET_ID,
                    range=update_range,
                    valueInputOption='USER_ENTERED',
                    body={"values": [[attendance_row[5]]]}
                ).execute()
                print(f" Đã cập nhật Time Out tại dòng {row_index}")
                return

        # Nếu chưa có dòng → thêm mới
        range_append = f"{today}!A2"
        sheet.values().append(
            spreadsheetId=SPREADSHEET_ID,
            range=range_append,
            valueInputOption='USER_ENTERED',
            body={"values": [attendance_row]}
        ).execute()
        print(f" Đã ghi mới dòng cho {student_id}")

    except HttpError as err:
        print(" Lỗi khi ghi dữ liệu:", err)

