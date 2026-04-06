import numpy as np
import cv2 as cv
  

def select_img_from_video(video_file, board_pattern, select_all=False, wait_msec=10, wnd_name='Camera Calibration'):
    video = cv.VideoCapture(video_file)
    assert video.isOpened()

   
    img_select = []
    while True:
      
        valid, img = video.read()
        if not valid:
            break

        if select_all:
            img_select.append(img)
        else:
            # Show the image
            display = img.copy()
            cv.putText(display, f'NSelect: {len(img_select)}', (10, 25), cv.FONT_HERSHEY_DUPLEX, 0.6, (0, 255, 0))
            cv.imshow(wnd_name, display)

            # Process the key event
            key = cv.waitKey(wait_msec)
            if key == ord(' '):             
                complete, pts = cv.findChessboardCorners(img, board_pattern)
                cv.drawChessboardCorners(display, board_pattern, pts, complete)
                cv.imshow(wnd_name, display)
                key = cv.waitKey()
                if key == ord('\r'):
                    img_select.append(img) 
            if key == 27:                  
                break

    cv.destroyAllWindows()
    return img_select

def calib_camera_from_chessboard(images, board_pattern, board_cellsize, K=None, dist_coeff=None, calib_flags=None):
   
    img_points = []
    for img in images:
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        complete, pts = cv.findChessboardCorners(gray, board_pattern)
        if complete:
            img_points.append(pts)
    assert len(img_points) > 0

   
    obj_pts = [[c, r, 0] for r in range(board_pattern[1]) for c in range(board_pattern[0])]
    obj_points = [np.array(obj_pts, dtype=np.float32) * board_cellsize] * len(img_points)

    
    return cv.calibrateCamera(obj_points, img_points, gray.shape[::-1], K, dist_coeff, flags=calib_flags)

if __name__ == '__main__':
    video_file = input("왜곡된 카메라 영상 이름을 적어주세요(실행 파일과 같은 폴더에 있어야 합니다.)")
    board_pattern = tuple(map(int, input("체커 보드의 x축 교차점, y축 교차점의 개수를 적어주세요(ex - 10 7)").split()))
    board_cellsize = float(input("체커 보드 한 칸의 길이를 적어주세요(미터 단위로 적어주세요! ex - 2.5cm -> 0.025)"))

    img_select = select_img_from_video(video_file, board_pattern)
    assert len(img_select) > 0, 'There is no selected images!'
    rms, K, dist_coeff, rvecs, tvecs = calib_camera_from_chessboard(img_select, board_pattern, board_cellsize)
    print("rms: ", rms, "\n", "K matrix: \n", K,"\n", "distortion coefficient: ", dist_coeff )

    distortion_video = input("영상 파일 이름을 적어주세요(실행 파일과 같은 폴더에 있어야 합니다.)")

    
    video = cv.VideoCapture(distortion_video)
    assert video.isOpened()

    
    show_rectify = True
    map1, map2 = None, None
    while True:
     
        valid, img = video.read()
        if not valid:
            break

    
        info = "Original"
        if show_rectify:
            if map1 is None or map2 is None:
                map1, map2 = cv.initUndistortRectifyMap(K, dist_coeff, None, None, (img.shape[1], img.shape[0]), cv.CV_32FC1)
            img = cv.remap(img, map1, map2, interpolation=cv.INTER_LINEAR)
            info = "Rectified"
        cv.putText(img, info, (10, 25), cv.FONT_HERSHEY_DUPLEX, 0.6, (0, 255, 0))

        cv.imshow("Geometric Distortion Correction", img)
        key = cv.waitKey(10)
        if key == ord(' '):     
            key = cv.waitKey()
        if key == 27:          
            break
        elif key == ord('\t'):  
            show_rectify = not show_rectify

    video.release()
    cv.destroyAllWindows()