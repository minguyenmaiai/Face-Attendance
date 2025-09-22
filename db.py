import mysql.connector

def get_students_connection():
    return mysql.connector.connect(
        host='192.168.2.159',
        user='webuser',
        password='123456',
        database='student_db'
    )
