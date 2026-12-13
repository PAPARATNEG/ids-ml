ARG IDS_LIVE_BASE=ids-ml:local
FROM amazoncorretto:8u514-al2023 AS jdk

FROM ${IDS_LIVE_BASE} AS compile-worker
USER root
COPY --from=jdk /usr/lib/jvm/java-1.8.0-amazon-corretto.x86_64/ /opt/jdk/
COPY run_stateful_cfm.py ./
COPY stateful_cfm/ ./stateful_cfm/
COPY docker/cicflowmeter/src/ /tmp/upstream/
RUN mkdir -p /tmp/stateful-src /opt/cicflowmeter/stateful-classes \
    && python -c 'from pathlib import Path; from run_stateful_cfm import write_closeable_reader, write_idle_generator; source = Path("/tmp/upstream"); output = Path("/tmp/stateful-src"); write_closeable_reader(output / "PacketReader.java", source / "PacketReader.java"); write_idle_generator(output / "FlowGenerator.java", source / "FlowGenerator.java")' \
    && /opt/jdk/bin/javac -encoding UTF-8 -cp '/opt/cicflowmeter/lib/*' \
        -d /opt/cicflowmeter/stateful-classes /tmp/stateful-src/*.java stateful_cfm/StatefulCmd.java

FROM ${IDS_LIVE_BASE}
COPY --from=compile-worker /opt/cicflowmeter/stateful-classes/ /opt/cicflowmeter/stateful-classes/
COPY ids_capture.py ids_live_spool.py run_live_ids.py run_stateful_cfm.py ./
ENTRYPOINT ["python", "run_live_ids.py", "--jobs", "2", "--measure"]
CMD ["--help"]
