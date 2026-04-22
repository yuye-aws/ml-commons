/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.common.finetune;

import java.io.IOException;
import java.time.Instant;
import java.time.temporal.ChronoUnit;

import org.junit.Assert;
import org.junit.Before;
import org.junit.Test;
import org.opensearch.common.io.stream.BytesStreamOutput;
import org.opensearch.common.xcontent.LoggingDeprecationHandler;
import org.opensearch.common.xcontent.XContentType;
import org.opensearch.core.xcontent.NamedXContentRegistry;
import org.opensearch.core.xcontent.ToXContent;
import org.opensearch.core.xcontent.XContentBuilder;
import org.opensearch.core.xcontent.XContentParser;
import org.opensearch.ml.common.MLTaskState;
import org.opensearch.ml.common.TestHelper;

public class MLFineTuneTaskTests {
    private MLFineTuneTask mlFineTuneTask;

    @Before
    public void setup() {
        Instant time = Instant.ofEpochSecond(1641600000);
        mlFineTuneTask = MLFineTuneTask
            .builder()
            .taskId("test_task_id")
            .indexId("test_index_id")
            .modelId("test_model_id")
            .taskType(MLFineTuneTaskType.FINE_TUNE)
            .state(MLTaskState.RUNNING)
            .indexName("test_index")
            .fieldName("test_field")
            .createTime(time.minus(1, ChronoUnit.MINUTES))
            .lastUpdateTime(time)
            .error("test_error")
            .tenantId("test_tenant")
            .build();
    }

    @Test
    public void testWriteTo() throws IOException {
        BytesStreamOutput output = new BytesStreamOutput();
        mlFineTuneTask.writeTo(output);
        MLFineTuneTask task2 = new MLFineTuneTask(output.bytes().streamInput());
        Assert.assertEquals(mlFineTuneTask, task2);
    }

    @Test
    public void toXContent() throws IOException {
        XContentBuilder builder = XContentBuilder.builder(XContentType.JSON.xContent());
        mlFineTuneTask.toXContent(builder, ToXContent.EMPTY_PARAMS);
        String taskContent = TestHelper.xContentBuilderToString(builder);
        Assert
            .assertEquals(
                "{\"task_id\":\"test_task_id\",\"index_id\":\"test_index_id\",\"model_id\":\"test_model_id\","
                    + "\"task_type\":\"FINE_TUNE\",\"state\":\"RUNNING\",\"index_name\":\"test_index\","
                    + "\"field_name\":\"test_field\",\"create_time\":1641599940000,"
                    + "\"last_update_time\":1641600000000,\"error\":\"test_error\","
                    + "\"tenant_id\":\"test_tenant\"}",
                taskContent
            );
    }

    @Test
    public void testParseRoundTrip() throws IOException {
        XContentBuilder builder = XContentBuilder.builder(XContentType.JSON.xContent());
        mlFineTuneTask.toXContent(builder, ToXContent.EMPTY_PARAMS);
        String jsonStr = TestHelper.xContentBuilderToString(builder);
        XContentParser parser = XContentType.JSON
            .xContent()
            .createParser(NamedXContentRegistry.EMPTY, LoggingDeprecationHandler.INSTANCE, jsonStr);
        parser.nextToken();
        MLFineTuneTask parsed = MLFineTuneTask.parse(parser);
        Assert.assertEquals(mlFineTuneTask, parsed);
    }

    @Test
    public void toXContent_NullValue() throws IOException {
        XContentBuilder builder = XContentBuilder.builder(XContentType.JSON.xContent());
        MLFineTuneTask task = MLFineTuneTask.builder().build();
        task.toXContent(builder, ToXContent.EMPTY_PARAMS);
        String taskContent = TestHelper.xContentBuilderToString(builder);
        Assert.assertEquals("{}", taskContent);
    }
}
