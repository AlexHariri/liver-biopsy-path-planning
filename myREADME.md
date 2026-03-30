# Aufruf
`python main.py -nc -nss -i "1.1" -v`

-nc : skips calculating collisions
-nss : skips taking screenshots
-v : starts visualization
-i : image id (e.g "1.1")


--dicompath /home/iwolf/python/m2olie/liver-biopsy-trajectory-visualization/data/raw/PATIENT_DICOM -i "1.1" -v

--dicompath data/raw/PATIENT_DICOM -i 1.1 -v -pro


`python analyze.py -i log -m barchart`

# x3d

    cd data/converted/1.1
    python -m http.server 8177

als scene.html in data/converted/1.1 ablegen

    <html>
    <head>
        <script type="text/javascript" src="https://www.x3dom.org/download/x3dom.js"></script>
    </head>
    <body>
        <x3d width="1000px" height="800px">
            <scene>
                <inline url="scene.x3d"></inline>
            </scene>
        </x3d>
    </body>
    </html>



