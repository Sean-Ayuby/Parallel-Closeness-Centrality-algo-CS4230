import networkx as nx
import numpy as np
import statistics

with open('output/Results', 'w') as f:
    f.write('output.\n')

def write_to_file(string):
    with open('output/Results', 'a') as f:
        f.write(string + '\n')

def get_top_nodes(nodes, top):
    sorted_items = sorted(nodes,reverse=True)
    return sorted_items[:5]

#read twitter file
print('reading list')
#source = 'twitter_combined.txt'

#set to comment when ready to run the main data
source = 'dummy_file_for_testing'

#convert to directed network
socialMedia_combined = nx.read_edgelist(source, create_using=nx.DiGraph(), nodetype=int)
socialMedia_matrix = nx.to_numpy_array(socialMedia_combined, weight='weight', nonedge=np.inf)

length = len(socialMedia_matrix)
for k in range(length):
    for i in range(length):
        for j in range(length):
            socialMedia_matrix[i][j] = min(socialMedia_matrix[i][j],socialMedia_matrix[i][k] + socialMedia_matrix[k][j])

#make array containing closeness centrality values
closeness_cent = np.zeros(length)
for i in range(length):
    for j in range(length):
         closeness_cent[i] =+ socialMedia_matrix[i][j]
    closeness_cent[i] = 1/(closeness_cent[i]/(length-1))

#find top 5 values
top_five_nodes = get_top_nodes(closeness_cent, 5)
for i in range(len(top_five_nodes)):
    write_to_file(str(top_five_nodes[i]))

#find average value
mean_value = statistics.mean(closeness_cent)
write_to_file("mean is")
write_to_file(str(mean_value))