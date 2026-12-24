# usage: enc4k.sh ig60|ig30|uhd
ls seg/*.mkv | grep -v part | sort | sed "s/^/file '/;s/$/'/" > listb_$1.txt
C="-color_range tv -colorspace bt709 -color_primaries bt709 -color_trc bt709 -movflags +faststart -t 12"
case $1 in
ig60) V="-vf scale=1080:1920:flags=lanczos+accurate_rnd,format=yuv420p -c:v libx264 -profile:v high -level 4.2 -preset medium -crf 14 -maxrate 34M -bufsize 60M -g 720 -keyint_min 720 -sc_threshold 0 -aq-mode 3";;
ig30) V="-vf fps=30,scale=1080:1920:flags=lanczos+accurate_rnd,format=yuv420p -c:v libx264 -profile:v high -level 4.1 -preset medium -crf 15 -maxrate 24M -bufsize 36M -g 30";;
uhd) V="-vf format=yuv420p -c:v libx264 -profile:v high -level 5.2 -preset fast -crf 18 -maxrate 60M -bufsize 90M -g 60";;
esac
ffmpeg -y -v error -f concat -safe 0 -i listb_$1.txt -i mix.wav -map 0:v -map 1:a $V -c:a aac -b:a 256k $C outb_$1.mp4
ffprobe -v error -count_packets -show_entries stream=codec_name,width,height,r_frame_rate,nb_read_packets,duration -show_entries format=size -of compact outb_$1.mp4
