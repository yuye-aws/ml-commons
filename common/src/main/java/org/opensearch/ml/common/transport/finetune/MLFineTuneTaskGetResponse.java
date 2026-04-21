/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.common.transport.finetune;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.UncheckedIOException;

import org.opensearch.core.action.ActionResponse;
import org.opensearch.core.common.io.stream.InputStreamStreamInput;
import org.opensearch.core.common.io.stream.OutputStreamStreamOutput;
import org.opensearch.core.common.io.stream.StreamInput;
import org.opensearch.core.common.io.stream.StreamOutput;
import org.opensearch.core.xcontent.ToXContent;
import org.opensearch.core.xcontent.ToXContentObject;
import org.opensearch.core.xcontent.XContentBuilder;
import org.opensearch.ml.common.finetune.MLFineTuneTask;

import lombok.Builder;
import lombok.Getter;

@Getter
public class MLFineTuneTaskGetResponse extends ActionResponse implements ToXContentObject {
    MLFineTuneTask mlFineTuneTask;

    @Builder
    public MLFineTuneTaskGetResponse(MLFineTuneTask mlFineTuneTask) {
        this.mlFineTuneTask = mlFineTuneTask;
    }

    public MLFineTuneTaskGetResponse(StreamInput in) throws IOException {
        super(in);
        mlFineTuneTask = MLFineTuneTask.fromStream(in);
    }

    @Override
    public void writeTo(StreamOutput out) throws IOException {
        mlFineTuneTask.writeTo(out);
    }

    @Override
    public XContentBuilder toXContent(XContentBuilder xContentBuilder, ToXContent.Params params) throws IOException {
        return mlFineTuneTask.toXContent(xContentBuilder, params);
    }

    public static MLFineTuneTaskGetResponse fromActionResponse(ActionResponse actionResponse) {
        if (actionResponse instanceof MLFineTuneTaskGetResponse) {
            return (MLFineTuneTaskGetResponse) actionResponse;
        }

        try (ByteArrayOutputStream baos = new ByteArrayOutputStream(); OutputStreamStreamOutput osso = new OutputStreamStreamOutput(baos)) {
            actionResponse.writeTo(osso);
            try (StreamInput input = new InputStreamStreamInput(new ByteArrayInputStream(baos.toByteArray()))) {
                return new MLFineTuneTaskGetResponse(input);
            }
        } catch (IOException e) {
            throw new UncheckedIOException("failed to parse ActionResponse into MLFineTuneTaskGetResponse", e);
        }
    }
}
