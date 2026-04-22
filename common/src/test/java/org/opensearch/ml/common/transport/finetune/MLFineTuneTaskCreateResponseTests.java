/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.common.transport.finetune;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;

import java.io.IOException;

import org.junit.Test;
import org.opensearch.common.io.stream.BytesStreamOutput;
import org.opensearch.common.xcontent.XContentType;
import org.opensearch.core.action.ActionResponse;
import org.opensearch.core.common.io.stream.StreamOutput;
import org.opensearch.core.xcontent.MediaTypeRegistry;
import org.opensearch.core.xcontent.ToXContent;
import org.opensearch.core.xcontent.XContentBuilder;

public class MLFineTuneTaskCreateResponseTests {

    @Test
    public void writeTo_Success() throws IOException {
        MLFineTuneTaskCreateResponse response = new MLFineTuneTaskCreateResponse("test_task_id");
        BytesStreamOutput bytesStreamOutput = new BytesStreamOutput();
        response.writeTo(bytesStreamOutput);
        MLFineTuneTaskCreateResponse parsedResponse = new MLFineTuneTaskCreateResponse(bytesStreamOutput.bytes().streamInput());
        assertEquals("test_task_id", parsedResponse.getTaskId());
    }

    @Test
    public void toXContent_Success() throws IOException {
        MLFineTuneTaskCreateResponse response = new MLFineTuneTaskCreateResponse("test_task_id");
        XContentBuilder builder = MediaTypeRegistry.contentBuilder(XContentType.JSON);
        response.toXContent(builder, ToXContent.EMPTY_PARAMS);
        assertNotNull(builder);
        String jsonStr = builder.toString();
        assertEquals("{\"task_id\":\"test_task_id\",\"status\":\"CREATED\"}", jsonStr);
    }

    @Test
    public void fromActionResponse_SameInstance() {
        MLFineTuneTaskCreateResponse response = new MLFineTuneTaskCreateResponse("test_task_id");
        MLFineTuneTaskCreateResponse result = MLFineTuneTaskCreateResponse.fromActionResponse(response);
        assertEquals(response, result);
    }

    @Test
    public void fromActionResponse_FromOther() throws IOException {
        MLFineTuneTaskCreateResponse response = new MLFineTuneTaskCreateResponse("test_task_id");
        ActionResponse actionResponse = new ActionResponse() {
            @Override
            public void writeTo(StreamOutput out) throws IOException {
                response.writeTo(out);
            }
        };
        MLFineTuneTaskCreateResponse result = MLFineTuneTaskCreateResponse.fromActionResponse(actionResponse);
        assertEquals("test_task_id", result.getTaskId());
    }
}
