/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.common.transport.finetune;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;

import java.io.IOException;
import java.time.Instant;

import org.junit.Before;
import org.junit.Test;
import org.opensearch.common.io.stream.BytesStreamOutput;
import org.opensearch.common.xcontent.XContentType;
import org.opensearch.core.action.ActionResponse;
import org.opensearch.core.common.io.stream.StreamOutput;
import org.opensearch.core.xcontent.MediaTypeRegistry;
import org.opensearch.core.xcontent.ToXContent;
import org.opensearch.core.xcontent.XContentBuilder;
import org.opensearch.ml.common.MLTaskState;
import org.opensearch.ml.common.finetune.MLFineTuneTask;
import org.opensearch.ml.common.finetune.MLFineTuneTaskType;

public class MLFineTuneTaskGetResponseTests {
    MLFineTuneTask mlFineTuneTask;

    @Before
    public void setUp() {
        mlFineTuneTask = MLFineTuneTask
            .builder()
            .taskId("test_task_id")
            .indexId("test_index_id")
            .modelId("test_model_id")
            .taskType(MLFineTuneTaskType.FINE_TUNE)
            .state(MLTaskState.CREATED)
            .indexName("test_index")
            .fieldName("test_field")
            .createTime(Instant.ofEpochMilli(123))
            .lastUpdateTime(Instant.ofEpochMilli(456))
            .error("test_error")
            .tenantId("test_tenant")
            .build();
    }

    @Test
    public void writeTo_Success() throws IOException {
        BytesStreamOutput bytesStreamOutput = new BytesStreamOutput();
        MLFineTuneTaskGetResponse response = MLFineTuneTaskGetResponse.builder().mlFineTuneTask(mlFineTuneTask).build();
        response.writeTo(bytesStreamOutput);
        MLFineTuneTaskGetResponse parsedResponse = new MLFineTuneTaskGetResponse(bytesStreamOutput.bytes().streamInput());
        assertEquals(response.mlFineTuneTask.getTaskId(), parsedResponse.mlFineTuneTask.getTaskId());
        assertEquals(response.mlFineTuneTask.getIndexId(), parsedResponse.mlFineTuneTask.getIndexId());
        assertEquals(response.mlFineTuneTask.getModelId(), parsedResponse.mlFineTuneTask.getModelId());
        assertEquals(response.mlFineTuneTask.getTaskType(), parsedResponse.mlFineTuneTask.getTaskType());
        assertEquals(response.mlFineTuneTask.getState(), parsedResponse.mlFineTuneTask.getState());
        assertEquals(response.mlFineTuneTask.getIndexName(), parsedResponse.mlFineTuneTask.getIndexName());
        assertEquals(response.mlFineTuneTask.getFieldName(), parsedResponse.mlFineTuneTask.getFieldName());
        assertEquals(response.mlFineTuneTask.getCreateTime(), parsedResponse.mlFineTuneTask.getCreateTime());
        assertEquals(response.mlFineTuneTask.getLastUpdateTime(), parsedResponse.mlFineTuneTask.getLastUpdateTime());
        assertEquals(response.mlFineTuneTask.getError(), parsedResponse.mlFineTuneTask.getError());
        assertEquals(response.mlFineTuneTask.getTenantId(), parsedResponse.mlFineTuneTask.getTenantId());
    }

    @Test
    public void toXContentTest() throws IOException {
        MLFineTuneTaskGetResponse response = MLFineTuneTaskGetResponse.builder().mlFineTuneTask(mlFineTuneTask).build();
        XContentBuilder builder = MediaTypeRegistry.contentBuilder(XContentType.JSON);
        response.toXContent(builder, ToXContent.EMPTY_PARAMS);
        assertNotNull(builder);
        String jsonStr = builder.toString();
        assertEquals(
            "{\"task_id\":\"test_task_id\","
                + "\"index_id\":\"test_index_id\","
                + "\"model_id\":\"test_model_id\","
                + "\"task_type\":\"FINE_TUNE\","
                + "\"state\":\"CREATED\","
                + "\"index_name\":\"test_index\","
                + "\"field_name\":\"test_field\","
                + "\"create_time\":123,"
                + "\"last_update_time\":456,"
                + "\"error\":\"test_error\","
                + "\"tenant_id\":\"test_tenant\"}",
            jsonStr
        );
    }

    @Test
    public void fromActionResponse_SameInstance() {
        MLFineTuneTaskGetResponse response = MLFineTuneTaskGetResponse.builder().mlFineTuneTask(mlFineTuneTask).build();
        MLFineTuneTaskGetResponse result = MLFineTuneTaskGetResponse.fromActionResponse(response);
        assertEquals(response, result);
    }

    @Test
    public void fromActionResponse_FromOther() throws IOException {
        MLFineTuneTaskGetResponse response = MLFineTuneTaskGetResponse.builder().mlFineTuneTask(mlFineTuneTask).build();
        ActionResponse actionResponse = new ActionResponse() {
            @Override
            public void writeTo(StreamOutput out) throws IOException {
                response.writeTo(out);
            }
        };
        MLFineTuneTaskGetResponse result = MLFineTuneTaskGetResponse.fromActionResponse(actionResponse);
        assertEquals("test_task_id", result.mlFineTuneTask.getTaskId());
        assertEquals("test_index_id", result.mlFineTuneTask.getIndexId());
        assertEquals("test_model_id", result.mlFineTuneTask.getModelId());
        assertEquals(MLFineTuneTaskType.FINE_TUNE, result.mlFineTuneTask.getTaskType());
        assertEquals(MLTaskState.CREATED, result.mlFineTuneTask.getState());
    }
}
