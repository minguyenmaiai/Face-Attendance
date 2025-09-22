import os

def delete_avatar_image(filename, upload_folder):
    result = {}
    photo_path = os.path.join(upload_folder, filename)

    if os.path.exists(photo_path):
        try:
            os.remove(photo_path)
            result['photo_deleted'] = True
        except Exception as e:
            result['photo_deleted'] = False
            result['photo_error'] = str(e)
    else:
        result['photo_deleted'] = False
        result['photo_error'] = 'Ảnh không tồn tại'

    return result


def delete_training_images(student_id, train_folder):
    deleted_images = 0
    for filename in os.listdir(train_folder):
        parts = filename.split(".")
        if len(parts) >= 4 and parts[1] == str(student_id):  # kiểm tra student_id nằm ở vị trí thứ 2
            try:
                os.remove(os.path.join(train_folder, filename))
                deleted_images += 1
            except Exception as e:
                print(f" Không thể xoá file {filename}: {e}")

    print(f" Đã xoá {deleted_images} ảnh khuôn mặt của sinh viên ID: {student_id}")
    if deleted_images == 0:
        print(" Không tìm thấy ảnh tương ứng để xoá ")
        result = {
            'training_images_deleted': deleted_images,
            'training_note': "Không tìm thấy ảnh tương ứng để xoá." if deleted_images == 0 else None
        }
    return result
