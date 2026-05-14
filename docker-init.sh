docker build -t blanks . && docker run -d --name blanks_c -v ./source:/app blanks && docker exec -it blanks_c /bin/bash
