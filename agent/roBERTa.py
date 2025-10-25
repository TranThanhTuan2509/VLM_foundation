import torch
from transformers import RobertaTokenizer, RobertaModel


# Check for GPU availability
device = 'cuda' if torch.cuda.is_available() else 'cpu'


class TextEmbed:
    def __int__(self):
        """Initialize the tokenizer and model"""
        self.tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
        self.model = RobertaModel.from_pretrained('roberta-base')
        self.model.eval()

    def get_sentence_embeddings(self, sentences: list):
        """
        Generate 768D sentence embeddings using RoBERTa with mean pooling.

        Args:
            sentences (list): List of sentences to embed.

        Returns:
            torch.Tensor: Tensor of shape (num_sentences, 768) containing embeddings.
        """
        # Move model to device
        self.model.to(device)

        # Tokenize sentences
        encoded_input = self.tokenizer(
            sentences,
            padding=True,           # Pad to the longest sequence
            truncation=True,        # Truncate to max length
            max_length=512,        # Suitable for short descriptions
            return_tensors='pt'    # Return PyTorch tensors
        )

        # Move input to device
        encoded_input = {key: val.to(device) for key, val in encoded_input.items()}

        # Get model outputs (last hidden states)
        with torch.no_grad():
            outputs = self.model(**encoded_input, output_hidden_states=True)

        # Extract token embeddings (last hidden state)
        token_embeddings = outputs.last_hidden_state  # Shape: (batch_size, seq_len, 768)

        # Perform mean pooling, accounting for attention mask
        attention_mask = encoded_input['attention_mask']
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
        sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
        sentence_embeddings = sum_embeddings / sum_mask  # Shape: (batch_size, 768)

        # Normalize embeddings
        sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)

        return sentence_embeddings
