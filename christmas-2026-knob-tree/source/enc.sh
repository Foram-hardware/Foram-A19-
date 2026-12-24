ls seg/*.mkv|sort|sed "s/^/file '/;s/$/'/">l.txt
S="-c:v libx264 -profile:v high -preset slow -pix_fmt yuv420p -bf 2 -aq-mode 3 -sc_threshold 0 -color_range tv -colorspace bt709 -color_primaries bt709 -color_trc bt709 -c:a aac -b:a 256k -movflags +faststart -t 10"
ffmpeg -y -v error -f concat -safe 0 -i l.txt -i mix.wav -map 0:v -map 1:a -vf format=yuv420p $S -crf 13 -maxrate 38M -bufsize 60M -level 4.2 -g 600 -keyint_min 600 out60.mp4 &
ffmpeg -y -v error -f concat -safe 0 -i l.txt -i mix.wav -map 0:v -map 1:a -vf "fps=30,format=yuv420p" $S -crf 13 -maxrate 30M -bufsize 45M -level 4.1 -g 300 -keyint_min 300 out30.mp4
wait
