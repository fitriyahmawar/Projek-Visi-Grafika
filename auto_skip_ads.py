import os
import time
import threading
import pyautogui

# AUTO SKIP ADS
def auto_skip_ads():

    print("[INFO] Bot Auto Skip Aktif")

    folder_path = "skip_ads"

    if not os.path.exists(folder_path):

        os.makedirs(folder_path)

        print(
            f"[!] Folder '{folder_path}' dibuat."
        )

        return

    while True:

        try:

            for filename in os.listdir(folder_path):

                if not filename.lower().endswith(".png"):
                    continue

                full_path = os.path.join(
                    folder_path,
                    filename
                )

                skip_button = pyautogui.locateCenterOnScreen(
                    full_path,
                    confidence=0.7
                )

                if skip_button is not None:

                    pyautogui.click(skip_button)

                    print(
                        f"[✔] Iklan dilewati menggunakan: {filename}"
                    )

                    time.sleep(2)

                    break

        except:
            pass

        time.sleep(1)


# START THREAD
def start_auto_skip():

    ads_thread = threading.Thread(
        target=auto_skip_ads,
        daemon=True
    )

    ads_thread.start()

    return ads_thread


# STANDALONE MODE
if __name__ == "__main__":

    auto_skip_ads()