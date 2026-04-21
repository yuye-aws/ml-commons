/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.common.transport.finetune;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotSame;
import static org.junit.Assert.assertNull;

import java.io.IOException;
import java.io.UncheckedIOException;

import org.junit.Before;
import org.junit.Test;
import org.opensearch.action.ActionRequest;
import org.opensearch.action.ActionRequestValidationException;
import org.opensearch.common.io.stream.BytesStreamOutput;
import org.opensearch.core.common.io.stream.StreamOutput;

public class MLFineTuneTaskGetRequestTests {
    private String taskId;

    @Before
    public void setUp() {
        taskId = "test_id";
    }

    @Test
    public void writeTo_Success() throws IOException {
        MLFineTuneTaskGetRequest request = MLFineTuneTaskGetRequest.builder().taskId(taskId).tenantId("test_tenant").build();
        BytesStreamOutput bytesStreamOutput = new BytesStreamOutput();
        request.writeTo(bytesStreamOutput);
        MLFineTuneTaskGetRequest parsedRequest = new MLFineTuneTaskGetRequest(bytesStreamOutput.bytes().streamInput());
        assertEquals(taskId, parsedRequest.getTaskId());
        assertEquals("test_tenant", parsedRequest.getTenantId());
    }

    @Test
    public void writeTo_Success_NullTenantId() throws IOException {
        MLFineTuneTaskGetRequest request = MLFineTuneTaskGetRequest.builder().taskId(taskId).build();
        BytesStreamOutput bytesStreamOutput = new BytesStreamOutput();
        request.writeTo(bytesStreamOutput);
        MLFineTuneTaskGetRequest parsedRequest = new MLFineTuneTaskGetRequest(bytesStreamOutput.bytes().streamInput());
        assertEquals(taskId, parsedRequest.getTaskId());
        assertNull(parsedRequest.getTenantId());
    }

    @Test
    public void validate_Success() {
        MLFineTuneTaskGetRequest request = MLFineTuneTaskGetRequest.builder().taskId(taskId).build();
        assertNull(request.validate());
    }

    @Test
    public void validate_Exception_NullTaskId() {
        MLFineTuneTaskGetRequest request = MLFineTuneTaskGetRequest.builder().build();
        ActionRequestValidationException exception = request.validate();
        assertEquals("Validation Failed: 1: ML fine tune task id can't be null;", exception.getMessage());
    }

    @Test
    public void fromActionRequest_Success() {
        MLFineTuneTaskGetRequest request = MLFineTuneTaskGetRequest.builder().taskId(taskId).build();
        ActionRequest actionRequest = new ActionRequest() {
            @Override
            public ActionRequestValidationException validate() {
                return null;
            }

            @Override
            public void writeTo(StreamOutput out) throws IOException {
                request.writeTo(out);
            }
        };
        MLFineTuneTaskGetRequest result = MLFineTuneTaskGetRequest.fromActionRequest(actionRequest);
        assertNotSame(result, request);
        assertEquals(result.getTaskId(), request.getTaskId());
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
        MLFineTuneTaskGetRequest.fromActionRequest(actionRequest);
    }
}
