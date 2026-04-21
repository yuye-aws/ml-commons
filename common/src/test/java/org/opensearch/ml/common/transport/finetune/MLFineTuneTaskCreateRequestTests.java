/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.common.transport.finetune;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotSame;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertTrue;

import java.io.IOException;
import java.io.UncheckedIOException;

import org.junit.Before;
import org.junit.Test;
import org.opensearch.action.ActionRequest;
import org.opensearch.action.ActionRequestValidationException;
import org.opensearch.common.io.stream.BytesStreamOutput;
import org.opensearch.common.xcontent.XContentType;
import org.opensearch.core.common.io.stream.StreamOutput;
import org.opensearch.core.xcontent.NamedXContentRegistry;
import org.opensearch.core.xcontent.XContentParser;
import org.opensearch.ml.common.finetune.MLFineTuneTaskType;

public class MLFineTuneTaskCreateRequestTests {
    private MLFineTuneTaskCreateRequest createRequest;

    @Before
    public void setUp() {
        createRequest = MLFineTuneTaskCreateRequest
            .builder()
            .tenantId("test_tenant")
            .taskType(MLFineTuneTaskType.FINE_TUNE)
            .indexName("test_index")
            .indexId("test_index_id")
            .fieldName("test_field")
            .modelId("test_model_id")
            .build();
    }

    @Test
    public void writeTo_Success() throws IOException {
        BytesStreamOutput bytesStreamOutput = new BytesStreamOutput();
        createRequest.writeTo(bytesStreamOutput);
        MLFineTuneTaskCreateRequest parsedRequest = new MLFineTuneTaskCreateRequest(bytesStreamOutput.bytes().streamInput());
        assertEquals("test_tenant", parsedRequest.getTenantId());
        assertEquals(MLFineTuneTaskType.FINE_TUNE, parsedRequest.getTaskType());
        assertEquals("test_index", parsedRequest.getIndexName());
        assertEquals("test_index_id", parsedRequest.getIndexId());
        assertEquals("test_field", parsedRequest.getFieldName());
        assertEquals("test_model_id", parsedRequest.getModelId());
    }

    @Test
    public void writeTo_NullTaskType_Success() throws IOException {
        MLFineTuneTaskCreateRequest request = MLFineTuneTaskCreateRequest
            .builder()
            .indexName("test_index")
            .indexId("test_index_id")
            .fieldName("test_field")
            .build();
        BytesStreamOutput bytesStreamOutput = new BytesStreamOutput();
        request.writeTo(bytesStreamOutput);
        MLFineTuneTaskCreateRequest parsedRequest = new MLFineTuneTaskCreateRequest(bytesStreamOutput.bytes().streamInput());
        assertNull(parsedRequest.getTaskType());
        assertEquals("test_index", parsedRequest.getIndexName());
    }

    @Test
    public void validate_Success() {
        assertNull(createRequest.validate());
    }

    @Test
    public void validate_Exception_NullTaskType() {
        MLFineTuneTaskCreateRequest request = MLFineTuneTaskCreateRequest
            .builder()
            .indexName("test_index")
            .indexId("test_index_id")
            .fieldName("test_field")
            .build();
        ActionRequestValidationException exception = request.validate();
        assertTrue(exception.getMessage().contains("task_type is required"));
    }

    @Test
    public void validate_Exception_NullIndexName() {
        MLFineTuneTaskCreateRequest request = MLFineTuneTaskCreateRequest
            .builder()
            .taskType(MLFineTuneTaskType.FINE_TUNE)
            .indexId("test_index_id")
            .fieldName("test_field")
            .build();
        ActionRequestValidationException exception = request.validate();
        assertTrue(exception.getMessage().contains("index_name is required"));
    }

    @Test
    public void validate_Exception_NullIndexId() {
        MLFineTuneTaskCreateRequest request = MLFineTuneTaskCreateRequest
            .builder()
            .taskType(MLFineTuneTaskType.FINE_TUNE)
            .indexName("test_index")
            .fieldName("test_field")
            .build();
        ActionRequestValidationException exception = request.validate();
        assertTrue(exception.getMessage().contains("index_id is required"));
    }

    @Test
    public void validate_Exception_NullFieldName() {
        MLFineTuneTaskCreateRequest request = MLFineTuneTaskCreateRequest
            .builder()
            .taskType(MLFineTuneTaskType.FINE_TUNE)
            .indexName("test_index")
            .indexId("test_index_id")
            .build();
        ActionRequestValidationException exception = request.validate();
        assertTrue(exception.getMessage().contains("field_name is required"));
    }

    @Test
    public void validate_Exception_AllNull() {
        MLFineTuneTaskCreateRequest request = MLFineTuneTaskCreateRequest.builder().build();
        ActionRequestValidationException exception = request.validate();
        assertTrue(exception.getMessage().contains("task_type is required"));
        assertTrue(exception.getMessage().contains("index_name is required"));
        assertTrue(exception.getMessage().contains("index_id is required"));
        assertTrue(exception.getMessage().contains("field_name is required"));
    }

    @Test
    public void parse_Success() throws IOException {
        String jsonStr = "{\"task_type\":\"FINE_TUNE\",\"index_name\":\"my_index\",\"index_id\":\"uuid-123\","
            + "\"field_name\":\"title\",\"model_id\":\"model-abc\"}";
        XContentParser parser = XContentType.JSON.xContent().createParser(NamedXContentRegistry.EMPTY, null, jsonStr);
        parser.nextToken();
        MLFineTuneTaskCreateRequest parsedRequest = MLFineTuneTaskCreateRequest.parse(parser, "tenant_1");
        assertEquals("tenant_1", parsedRequest.getTenantId());
        assertEquals(MLFineTuneTaskType.FINE_TUNE, parsedRequest.getTaskType());
        assertEquals("my_index", parsedRequest.getIndexName());
        assertEquals("uuid-123", parsedRequest.getIndexId());
        assertEquals("title", parsedRequest.getFieldName());
        assertEquals("model-abc", parsedRequest.getModelId());
    }

    @Test
    public void parse_WithoutModelId_Success() throws IOException {
        String jsonStr = "{\"task_type\":\"REFRESH_EMBEDDING\",\"index_name\":\"my_index\","
            + "\"index_id\":\"uuid-123\",\"field_name\":\"title\"}";
        XContentParser parser = XContentType.JSON.xContent().createParser(NamedXContentRegistry.EMPTY, null, jsonStr);
        parser.nextToken();
        MLFineTuneTaskCreateRequest parsedRequest = MLFineTuneTaskCreateRequest.parse(parser, null);
        assertNull(parsedRequest.getTenantId());
        assertEquals(MLFineTuneTaskType.REFRESH_EMBEDDING, parsedRequest.getTaskType());
        assertNull(parsedRequest.getModelId());
    }

    @Test
    public void fromActionRequest_Success_SameInstance() {
        assertSame(MLFineTuneTaskCreateRequest.fromActionRequest(createRequest), createRequest);
    }

    @Test
    public void fromActionRequest_Success_FromActionRequest() {
        ActionRequest actionRequest = new ActionRequest() {
            @Override
            public ActionRequestValidationException validate() {
                return null;
            }

            @Override
            public void writeTo(StreamOutput out) throws IOException {
                createRequest.writeTo(out);
            }
        };
        MLFineTuneTaskCreateRequest request = MLFineTuneTaskCreateRequest.fromActionRequest(actionRequest);
        assertNotSame(request, createRequest);
        assertEquals(createRequest.getTaskType(), request.getTaskType());
        assertEquals(createRequest.getIndexName(), request.getIndexName());
        assertEquals(createRequest.getIndexId(), request.getIndexId());
        assertEquals(createRequest.getFieldName(), request.getFieldName());
    }

    @Test(expected = UncheckedIOException.class)
    public void fromActionRequest_IOException() {
        ActionRequest actionRequest = new ActionRequest() {
            @Override
            public ActionRequestValidationException validate() {
                return null;
            }

            @Override
            public void writeTo(StreamOutput out) throws IOException {
                throw new IOException("test");
            }
        };
        MLFineTuneTaskCreateRequest.fromActionRequest(actionRequest);
    }
}
