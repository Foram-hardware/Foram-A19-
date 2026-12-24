printf "file 'p%s.mkv'\n" 0 1 2 3 > list.txt
ffmpeg -y -v error -f concat -safe 0 -i list.txt -i mix.wav -vf "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p" -c:v libx264 -profile:v high -level 4.1 -preset medium -crf 15 -maxrate 24M -bufsize 36M -g 30 -color_range tv -colorspace bt709 -color_primaries bt709 -color_trc bt709 -c:a aac -b:a 256k -movflags +faststart -t 12 final.mp4
ffprobe -v error -show_entries stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames,color_space,color_range,duration -show_entries format=size,duration -of compact final.mp4
