import os

import cv2


def extract_frames(video_path, output_dir, extract_every_n_frames=15):
    # 비디오 파일 열기
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return

    # 출력 폴더가 없으면 생성
    os.makedirs(output_dir, exist_ok=True)

    frame_count = 0
    saved_count = 0

    print(f"비디오에서 프레임 추출을 시작합니다... (저장 폴더: {output_dir})")

    while True:
        success, frame = cap.read()

        if not success:
            break

        # extract_every_n_frames 마다 1장씩 저장 (예: 30fps 영상에서 15로 설정하면 1초에 2장 저장)
        if frame_count % extract_every_n_frames == 0:
            output_filepath = os.path.join(output_dir, f"frame_{saved_count:04d}.jpg")
            cv2.imwrite(output_filepath, frame)
            saved_count += 1

        frame_count += 1

    cap.release()
    print(
        f"추출 완료! 총 {saved_count}장의 이미지가 {output_dir} 폴더에 저장되었습니다."
    )


if __name__ == "__main__":
    # 영상 경로 설정 (기존 play_video1.mp4 경로)
    video_file = "/Users/dwlee/Documents/github/reachy_mini/hello_world/hello_world/static/videos/play_video1.mp4"

    # 추출한 이미지를 저장할 폴더 (Roboflow 업로드용)
    output_folder = (
        "/Users/dwlee/Documents/github/reachy_mini/hello_world/dataset_frames"
    )

    # 초당 몇 장을 뽑을지 결정 (보통 영상이 30FPS이므로, 15로 설정하면 1초당 2장 캡처)
    # 움직임이 빠르다면 10(초당 3장) 정도로 낮춰도 좋습니다.
    extract_every_n_frames = 15

    extract_frames(video_file, output_folder, extract_every_n_frames)
