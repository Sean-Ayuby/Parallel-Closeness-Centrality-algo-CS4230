# mpiexec -n 4 python -u main.py
from itertools import chain

import networkx as nx
import statistics
import time
from mpi4py import MPI

with open('output/Results', 'w') as f:
    f.write('output.\n')

def write_to_file(string):
    with open('output/Results', 'a') as f:
        f.write(string + '\n')
    print("wrote to file: "+ string)

def get_top_nodes(nodes, top):
    sorted_items = sorted(nodes,reverse=True)
    return sorted_items[:5]

def dijkstra(graph, start):
    return 1



comm = MPI.COMM_WORLD
size = comm.Get_size()
rank = comm.Get_rank()

#set to comment when ready to run the main data
source = 'dummy_file_for_testing'

#convert to directed network
socialMedia_combined = nx.read_edgelist(source, create_using=nx.DiGraph(), nodetype=int)

#extract dataset for every processor

workDone = []
#check if we are running the program with multiple processors
startWatch = time.perf_counter()
if size > 1:
    #PARALLEL CODE--------------------------------------------------------------------------------------------
    print("rank" + str(rank) + " start")
    if rank == 0:

        # MASTER RANK-----------------------------------------------------------------------------------------
        print("master rank initialized")
        statusMPI = MPI.Status()
        #make a stack to hold all graph nodes
        #so we can remove them later like a to do list
        masterStack = list(socialMedia_combined.nodes())

        while masterStack:
            #pop graph nodes to other processors as a way to distribute work
            nodeSource = masterStack.pop()

            #find a destination for send call
            readyProcessor = comm.recv(source=MPI.ANY_SOURCE, tag=10, status=statusMPI)
            sourceNum = statusMPI.Get_source()

            #send the source node to a processor
            comm.ssend(nodeSource, dest=sourceNum, tag=11)
            print("master rank sent " + str(nodeSource) +" to " + str(sourceNum))

        #request workers to retire
        for p in range(size):
            if p > 0:
                comm.ssend("end", dest=p, tag=11)





    else:
        # WORKER RANK------------------------------------------------------------------------------------------
        print("worker rank " + str(rank) + " initialized")
        workerData = 0
        #looping until the program assignment from the master ends
        while workerData != "end":
            #notify master processor that processor is looking for work
            sendWorkRequest = comm.send("READY", dest=0, tag=10)
            workerData = comm.recv(source=0, tag=11)
            print("worker rank " + str(rank) + " received " + str(workerData))

            if workerData != "end":
                workDone.append(dijkstra(socialMedia_combined, workerData))



else:
    #NON PARALLEL CODE-------------------------------------------------------------------------------------------
    print("non parallel code")

#FINALIZING DATA-------------------------------------------------------------------------------------------------
if size > 1:
    processorReport = ''
    # gather all data
    workBasket = comm.gather(workDone, root=0)

    #report statistics for workers
    if rank != 0:
        totalTime = time.perf_counter() - startWatch
        processorReport = f"worker rank {rank}  retired with {len(workDone)} nodes processed in {totalTime} seconds"
        processorReports = comm.gather(processorReport, root=0)

    elif rank == 0:
        #send processor stats to results file
        processorReports = comm.gather(processorReport, root=0)
        for r in processorReports:
            write_to_file(r)

        # process all centrality data with master rank
        workingArray = list(chain.from_iterable(workBasket))
        result = 0

        #find mean
        mean_value = statistics.mean(workingArray)
        write_to_file("Master rank found the mean is " + str(mean_value))

        # find top 5 values
        write_to_file("top 5 values are:")
        top_five_nodes = get_top_nodes(workingArray, 5)
        for i in top_five_nodes:
            write_to_file(str(i))

        #total stats
        totalTime = time.perf_counter() - startWatch
        write_to_file(str(len(workingArray))+ " total nodes processed in " + str(totalTime)+ " seconds")
        write_to_file("within the dataset of " + str(len(list(socialMedia_combined.nodes()))) + " nodes")
# mpiexec -n 4 python -u main.py