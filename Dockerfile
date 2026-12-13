FROM amazoncorretto:8u514-al2023-jre AS java-runtime

FROM python:3.11-slim-bookworm AS http-signatures
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY docker/libinjection/src/ ./
RUN gcc -O2 -fPIC -shared libinjection_sqli.c libinjection_xss.c libinjection_html5.c \
    -o /usr/local/lib/libinjection.so

FROM python:3.11-slim-bookworm

ENV JAVA_HOME=/opt/java/openjdk \
    LANG=C.UTF-8 \
    TZ=UTC \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLCONFIGDIR=/tmp/ids-matplotlib
ENV PATH="${JAVA_HOME}/bin:${PATH}"

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        libgomp1 libpcap0.8 libstdc++6 wireshark-common \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 1000 --create-home --user-group ids \
    && mkdir -p /captures \
    && install -d -o ids -g ids /results

COPY --from=java-runtime /usr/lib/jvm/java-1.8.0-amazon-corretto.x86_64/jre/ /opt/java/openjdk/
COPY docker/cicflowmeter/ /opt/cicflowmeter/

# Эта сборка jNetPcap ищет libpcap по имени без номера версии.
RUN ln -s /usr/lib/x86_64-linux-gnu/libpcap.so.0.8 /opt/cicflowmeter/lib/native/libpcap.so \
    && test -e /opt/cicflowmeter/lib/native/libpcap.so \
    && java -version \
    && capinfos --version \
    && dependencies="$(LD_LIBRARY_PATH=/opt/cicflowmeter/lib/native \
        ldd /opt/cicflowmeter/lib/native/libjnetpcap*.so)" \
    && printf '%s\n' "$dependencies" \
    && ! printf '%s\n' "$dependencies" | grep -F 'not found'

WORKDIR /opt/ids
COPY requirements-train.txt requirements-dashboard.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: \
    -r requirements-train.txt -r requirements-dashboard.txt scipy==1.17.1

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends tshark \
    && rm -rf /var/lib/apt/lists/*
COPY --from=http-signatures /usr/local/lib/libinjection.so /usr/local/lib/libinjection.so
COPY docker/libinjection/COPYING /usr/local/share/doc/libinjection/COPYING
COPY docker/ipv6/CICFlowMeter-4.0.jar /opt/cicflowmeter/ipv6/CICFlowMeter-4.0.jar

COPY *.py ./
COPY dashboard/ ./dashboard/
COPY runs/ ./runs/
RUN install -d -o ids -g ids /opt/ids/logs

USER 1000:1000
CMD ["python", "ids_dashboard.py", "--host", "0.0.0.0", "--runs-dir", "/results"]
